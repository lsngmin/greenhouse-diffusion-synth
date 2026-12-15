# Data

## Source

NUTRICONTROL multi-site greenhouse dataset (commercial greenhouses in Spain, 15-minute sampling), released under CC BY 4.0.

- J. Carlavilla-Lázaro, V. C. Sánchez, C. T. Calafate, C. García Sáez, J. Morales-García, and J. M. Cecilia, "A Multi-Site Greenhouse Climate and Control Dataset from Commercial Facilities in Spain (2021–2026)", Data in Brief, Vol. 69, Article 113345, 2026.
- Archive: https://doi.org/10.5281/zenodo.21037153

The raw CSV files are not redistributed here. To rerun preprocessing, place them in `data/raw/nutricontrol/`:

```
Cartagena_comp0_15min.csv  Cartagena_comp1_15min.csv  Cartagena_comp2_15min.csv  Cartagena_meteo_15min.csv
Navarra_comp0_15min.csv    Navarra_comp1_15min.csv    Navarra_meteo_15min.csv
Alava_15min.csv
```

## Processed windows (included)

The folders below are the output of `scripts/01_preprocess.sh` and are the exact inputs of every experiment in the paper. They are derived from the dataset above and carry the same CC BY 4.0 license.

| Folder | Condition | Channels |
|---|---|---|
| `processed/` | Cartagena, winter (main experiment) | T_in, T_out, RH_out, Rad, VentSP |
| `processed_summer/` | Cartagena, summer | same |
| `processed_navarra/` | Navarra, winter | T_in, RH_in, T_out, RH_out, Rad, VentSP |
| `processed_alava/` | Álava, winter | T_in, RH_in, T_out, RH_out, Rad, PIPE_TEMP |

Each `*.npz` holds 24-hour windows (96 steps, stride 6 hours) in physical units with a train / val / test label per window; `*_norm.json` holds train-split statistics and `preprocess_report.json` the number of candidate and valid windows. Gaps of up to 2 hours in environment variables are linearly interpolated; windows containing longer gaps are dropped. Split dates are in `configs/nutricontrol*.json`.
