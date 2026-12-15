# Evaluating the Potential of Diffusion-Generated Synthetic Time Series to Substitute Real Data for Greenhouse Climate Forecasting

English | [한국어](README.ko.md)

Code and result files for reproducing the experiments, tables and figures of the paper.

> Yi-Na Jeong, Su-rak Son, Seung-Min Lee, "Evaluating the Potential of Diffusion-Generated Synthetic Time Series to Substitute Real Data for Greenhouse Climate Forecasting", Journal of Korea Institute of Information, Electronics, and Communication Technology (KIIECT), 2026 (accepted 2026-11-27). The paper is written in Korean.
>
> 정이나, 손수락, 이승민, "시설원예 환경 예측을 위한 확산 모델 기반 합성 시계열의 실제 데이터 대체 가능성 평가", 한국정보전자통신기술학회 논문지, 2026.

## Summary

Greenhouses that have just started operating have too little measured data to train a climate forecasting model. This study tests whether synthetic time series can stand in for measured data when forecasting indoor temperature in a tomato greenhouse, and whether adding them helps. A diffusion model (Diffusion-TS) generates indoor temperature conditioned on observed external variables, and PatchTST and GRU forecasters trained on the synthetic data are compared with those trained on real data under the same training budget.

With two weeks of data, training on conditional synthetic temperature raised MAE by 0.09 °C (PatchTST) and 0.13 °C (GRU) relative to real data; with the full winter, MAE was lower by 0.09 °C and 0.06 °C. Adding synthetic data improved on simply duplicating real data only slightly, and only with the full winter. Two weeks of observations may therefore be enough to generate substitute training data for a newly operating greenhouse.

## Contents

| Path | Description |
|---|---|
| `src/` | Preprocessing (`preprocess.py`), dataset class for Diffusion-TS (`gh_dataset.py`), forecaster training and evaluation (`forecast.py`) |
| `configs/` | Per-greenhouse preprocessing settings and data splits, Diffusion-TS configuration |
| `scripts/` | Step-by-step run scripts (`01` to `06`) and the generation, evaluation, table and figure scripts |
| `data/processed*/` | Preprocessed 24-hour windows, the input of every experiment. Source and format are described in [data/README.md](data/README.md) |
| `results/synth/` | Synthetic data used in the paper |
| `results/forecast/`, `results/fidelity/` | Raw per-seed results of the paper's experiments |
| `results/tables.md` | Tables rebuilt from the result files |
| `envs/` | Package lists of the two conda environments used for the experiments |

## Tables and figures

| Paper | Produced by | Files used |
|---|---|---|
| Table 1 (data splits) | `make_tables.py` | `configs/nutricontrol*.json`, `results/forecast/*.json` |
| Table 2 (inputs and outputs) | `make_tables.py` (descriptive, no numbers) | `scripts/gen_synth.py`, `src/forecast.py` |
| Table 3 (training settings) | `make_tables.py` (gradient updates) | `results/forecast/exp_val_curve.json`, `src/forecast.py` |
| Table 4 (MAE by training data) | `make_tables.py` | `exp_steps.json`, `exp_final_patchtst.json`, `exp_final_gru.json` |
| Table 5 (other greenhouses, season, variable) | `make_tables.py` | `exp_final_sites.json` |
| Table 6 (statistical similarity) | `make_tables.py` | `results/fidelity/exp.json` |
| Fig. 1 (experimental procedure) | Illustration (see the paper) | none |
| Fig. 2 (change when substituting real data) | `plot_fig2_substitution.py` | values of Table 4 |
| Fig. 3 (effect of adding synthetic data) | `plot_fig3_addition.py` | values of Table 4 |
| Fig. 4 (autocorrelation, temperature difference) | `plot_fig4_fidelity.py` | `data/processed/`, `results/synth/` |

## Quick check (tables and figures only, no training)

Runs in a few seconds without a GPU.

```bash
pip install -r requirements.txt
bash scripts/06_tables_figures.sh
```

Tables are written to `results/rerun/tables.md` and figures to `results/rerun/figs/`. The tables should be identical to `results/tables.md`. The figure files printed in the paper are not included in this repository; Figs. 2, 3 and 4 can be redrawn with the script above. In the experiment environment Figs. 2 and 4 come out byte-identical to the paper's figures. Fig. 3 was drawn for the paper with a Windows font (Malgun Gothic), so on Linux only the font differs. Figure labels are in Korean.

## Full reproduction

### Environments

| Environment | Used for | Install |
|---|---|---|
| `gh-diff` (Python 3.11, torch 2.6.0 + cu124) | Diffusion-TS, forecasting, similarity evaluation, tables and figures | `requirements.txt` |
| `dgan` (Python 3.10) | DoppelGANger | `requirements-dgan.txt` |

Diffusion-TS is the official implementation, used without modification.

```bash
git clone https://github.com/Y-debug-sys/Diffusion-TS third_party/Diffusion-TS
git -C third_party/Diffusion-TS checkout 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5
```

If it is cloned elsewhere, set `DTS=/path/to/Diffusion-TS`.

### Steps

Run every script from the repository root. Outputs go to `results/rerun/`, so the included result files are never overwritten. The GPU can be chosen with, for example, `GPU=1`.

| Step | Command | Environment | Description |
|---|---|---|---|
| 1 | `bash scripts/01_preprocess.sh` | gh-diff | Builds 24-hour windows from the raw CSV files. Optional, since the output is included in `data/processed*/` |
| 2 | `bash scripts/02_generate_diffusion.sh` | gh-diff | Trains Diffusion-TS and generates unconditional and conditional synthetic data |
| 3 | `bash scripts/03_generate_gan.sh` | dgan | Trains DoppelGANger and generates synthetic data |
| 4 | `bash scripts/04_forecast.sh` | gh-diff | The 82 forecasting runs of Tables 3, 4 and 5 (5 seeds each) |
| 5 | `bash scripts/05_fidelity.sh` | gh-diff | Similarity metrics and discriminative score of Table 6 |
| 6 | `RES=results/rerun bash scripts/06_tables_figures.sh` | gh-diff | Builds tables and figures from the rerun results |

Steps 4 and 5 use the included synthetic data (`results/synth/`) by default. To use synthetic data newly generated in steps 2 and 3, add `SYNTH_DIR=results/rerun/synth`. Each line of `04_forecast.sh` was generated from the run arguments recorded in the result files.

## Experimental settings

- **Data**: NUTRICONTROL, 15-minute interval. The main experiment uses winter data from three compartments of a tomato greenhouse in Cartagena, trained on 2024-11-01 to 2025-02-14 and tested on 2025-11-01 to 2026-02-16. The 2-week condition uses only the first 14 days of the training period (`--max_days 14`).
- **Variables**: indoor temperature, outdoor temperature, outdoor humidity, solar radiation, ventilation setpoint. Navarra and Álava add indoor humidity, and Álava uses heating pipe temperature instead of the ventilation setpoint.
- **Generation**: Diffusion-TS with 10,000 updates (for the full winter, 10,000 was selected by validation among checkpoints saved every 2,000 updates) and 500 diffusion steps. Conditional generation fixes the external variables to their observed values and generates indoor temperature (and indoor humidity where applicable) by imputation. DoppelGANger was trained for 1,000 epochs, selected by validation every 200 epochs, and the same value was used for the 2-week condition.
- **Forecasting**: 18 hours of input (72 steps), 6 hours of output (24 steps), PatchTST and GRU, MSE loss, Adam, learning rate 0.001 with cosine decay, batch size 64, 5 seeds. The metric is MAE over the whole 6-hour horizon.
- **Training budget**: the number of gradient updates was chosen on the validation split (760 for 2 weeks; 3,040 for PatchTST and 6,080 for GRU on the full winter) and applied to every configuration of the same period. `forecast.py` converts `--steps` to epochs by dividing by the number of batches. The additional conditions of Table 5 use the same budgets for PatchTST (760 for 2 weeks, 3,040 for the full period).
- **Similarity**: the discriminative score is |accuracy − 0.5| of a 2-layer GRU classifier, averaged over 3 seeds.

## Notes on reproduction

- **Standard deviation**: the ± values in the paper are sample standard deviations (n − 1) over 5 seeds.
- **Percentage changes**: the changes in the text and in Figs. 2 and 3 of the paper were computed from the Table 4 values rounded to two decimals. `make_tables.py` uses the unrounded means, so a few cells differ by 1 percentage point (for example, conditional diffusion with GRU on 2 weeks: +5.5% versus +5.6%).
- **GAN discriminative score in Table 6**: the paper prints 0.191, while the result file (`results/fidelity/exp.json`) gives 0.091 (per seed 0.004, 0.266, 0.005).
- **Randomness**: synthetic data generation and forecaster training may give slightly different numbers depending on the GPU and library versions. The numbers of the paper are reproduced exactly from the included synthetic data and result files.

## Data and code sources

- Data: Carlavilla-Lázaro et al., "A Multi-Site Greenhouse Climate and Control Dataset from Commercial Facilities in Spain (2021–2026)", Data in Brief, 2026. CC BY 4.0. https://doi.org/10.5281/zenodo.21037153
- Diffusion-TS: Yuan and Qiao, ICLR 2024. https://github.com/Y-debug-sys/Diffusion-TS
- DoppelGANger: Lin et al., IMC 2020. The gretel-synthetics implementation was used.
- PatchTST: Nie et al., ICLR 2023. A simplified implementation is included in `src/forecast.py`.

## Acknowledgment

This research was supported by the ANCHOR program through the Gangwon ANCHOR Center, funded by the Ministry of Education and the Gangwon State, Republic of Korea (2026-ANCHOR-10-001).

## License

- Code (`src/`, `scripts/`, `configs/`): MIT License (`LICENSE`)
- Data and results (`data/`, `results/`): CC BY 4.0 (`LICENSE-DATA`). The files in `data/` are derived from the NUTRICONTROL dataset (CC BY 4.0, DOI 10.5281/zenodo.21037153).
