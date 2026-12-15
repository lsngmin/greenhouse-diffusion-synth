"""Derive a Diffusion-TS yaml from configs/dts_winter.yaml with overrides (fixed 10k steps, single milestone).
Usage: python make_dts_cfg.py --base dts_winter.yaml --out X.yaml --name NAME --npz a.npz b.npz --results_folder DIR
       [--seq_length 336] [--feature_size 6] [--max_days 14] [--targets T_in RH_in]"""
import argparse
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--npz", nargs="+", required=True); ap.add_argument("--results_folder", required=True)
ap.add_argument("--seq_length", type=int, default=96); ap.add_argument("--feature_size", type=int, default=5)
ap.add_argument("--max_days", type=int, default=None); ap.add_argument("--targets", nargs="+", default=["T_in"])
ap.add_argument("--max_epochs", type=int, default=10000)
a = ap.parse_args()
c = yaml.safe_load(open(a.base))
c["model"]["params"]["seq_length"] = a.seq_length; c["model"]["params"]["feature_size"] = a.feature_size
c["solver"]["max_epochs"] = a.max_epochs; c["solver"]["save_cycle"] = a.max_epochs; c["solver"]["results_folder"] = a.results_folder
for key in ("train_dataset", "test_dataset"):
    p = c["dataloader"][key]["params"]
    p["npz_paths"] = a.npz; p["window"] = a.seq_length; p["name"] = a.name + ("_cond" if key == "test_dataset" else "")
    if a.max_days is not None:
        p["max_days"] = a.max_days
    if key == "test_dataset":
        p["target_channels"] = a.targets
yaml.safe_dump(c, open(a.out, "w"), sort_keys=False)
print("wrote", a.out)
