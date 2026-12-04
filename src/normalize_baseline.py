"""
Task 2: per-person baseline normalisation.

    python src/normalize_baseline.py                  # z-score (default)
    python src/normalize_baseline.py --mode center    # subtract the baseline mean only

Every person's features are re-expressed relative to THEIR OWN resting baseline,
so "EDA = 8 uS" stops meaning the same thing for someone who rests at 1 uS and
someone who rests at 13 uS. The baseline is the first 10 windows (about 5 minutes)
of each person's baseline condition (label 1), standing in for a calibration
period at rest. Only that person's own data is used, so nothing leaks between people.
"""
import argparse
from pathlib import Path

import pandas as pd

CSV = Path("data/processed/wesad_features_60s.csv")
N_BASELINE = 10
FEATURES = [
    "hr_mean", "hr_std", "hrv_rmssd", "hrv_sdnn",
    "eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range",
    "temp_mean", "temp_std", "temp_slope",
    "acc_magnitude_mean", "acc_magnitude_std",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zscore", "center"], default="zscore")
    mode = ap.parse_args().mode

    df = pd.read_csv(CSV)
    out = df.copy()
    for subject, g in df.groupby("subject", sort=False):          # rows are already in time order
        base = g[g["label"] == 1].head(N_BASELINE)
        if len(base) < N_BASELINE:
            print(f"WARNING: {subject} has only {len(base)} baseline windows")
        mean = base[FEATURES].mean()
        std = base[FEATURES].std(ddof=0).clip(lower=1e-6)          # floor avoids dividing by ~0
        shifted = g[FEATURES] - mean
        out.loc[g.index, FEATURES] = shifted / std if mode == "zscore" else shifted

    path = CSV.with_name(f"wesad_features_60s_{mode}.csv")
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} windows ({mode}) to {path}")
    print("\nCheck: average of eda_mean per subject BEFORE and AFTER (the spread across people should collapse)")
    print(pd.DataFrame({"before": df.groupby("subject")["eda_mean"].mean(),
                        "after": out.groupby("subject")["eda_mean"].mean()}).round(2).to_string())


if __name__ == "__main__":
    main()
