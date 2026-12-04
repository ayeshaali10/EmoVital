"""
Does the physiological model fire on "aroused but calm" moments (amusement)
while the emotion model correctly says "not stressed"?

    python src/decoupling_check.py                      # raw features
    python src/decoupling_check.py <path to another csv>   # e.g. the normalised file

Uses leave-one-subject-out predictions, so every probability comes from a model
that never saw that person. Also saves them to data/processed/oof_predictions.csv
(we reuse them later to tune the fusion weights).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/wesad_features_60s.csv")
OUT = CSV.parent / ("oof_predictions.csv" if len(sys.argv) <= 1 else f"oof_predictions_{CSV.stem}.csv")

EDA = ["eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range"]
CARDIO = ["hr_mean", "hr_std", "hrv_rmssd", "hrv_sdnn"]
TEMP = ["temp_mean", "temp_std", "temp_slope"]
MOTION = ["acc_magnitude_mean", "acc_magnitude_std"]
CONDITIONS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}


def oof_probs(df, features, target):
    """Out-of-fold probability for every window, from a model trained on the other subjects."""
    X, y, groups = df[features], df[target], df["subject"]
    prob = np.zeros(len(df))
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        y_train = y.iloc[train_idx]
        pos = int(y_train.sum())
        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42,
                              eval_metric="logloss", scale_pos_weight=(len(y_train) - pos) / max(pos, 1))
        model.fit(X.iloc[train_idx], y_train)
        prob[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return prob


def report(df, emotion_col, title):
    d = df.assign(flag_physio=(df["p_physio"] >= 0.5).astype(int),
                  flag_emotion=(df[emotion_col] >= 0.5).astype(int))
    tab = d.groupby("condition").agg(windows=("label", "size"),
                                     mean_p_physio=("p_physio", "mean"),
                                     mean_p_emotion=(emotion_col, "mean"),
                                     physio_flagged=("flag_physio", "mean"),
                                     emotion_flagged=("flag_emotion", "mean"))
    tab = tab.loc[[c for c in CONDITIONS.values() if c in tab.index]]
    print("=" * 72)
    print(title)
    print(tab.round(2).to_string())

    amu = d[d["condition"] == "amusement"]
    stress = d[d["condition"] == "stress"]
    alarms = amu[amu["flag_physio"] == 1]
    if len(alarms):
        calm = (alarms["flag_emotion"] == 0).mean()
        print(f"\nAmusement: the physiological model alone would raise an alert on {amu['flag_physio'].mean():.0%} of windows;")
        print(f"           the emotion model says 'not stressed' on {calm:.0%} of those alerts.")
    print(f"Stress:    both models flag the window (compound alert) on "
          f"{((stress['flag_physio'] == 1) & (stress['flag_emotion'] == 1)).mean():.0%} of windows.")
    print(f"Correlation between the two probabilities across all windows: "
          f"{np.corrcoef(d['p_physio'], d[emotion_col])[0, 1]:.2f}  (close to 1.0 would mean the branches are redundant)\n")


def main():
    df = pd.read_csv(CSV)
    df["physio_arousal"] = df["label"].isin([2, 3]).astype(int)
    df["condition"] = df["label"].map(CONDITIONS)

    df["p_physio"] = oof_probs(df, CARDIO + TEMP + MOTION, "physio_arousal")
    df["p_emotion_eda"] = oof_probs(df, EDA, "is_stressed")
    df["p_emotion_eda_cardio"] = oof_probs(df, EDA + ["hrv_rmssd", "hrv_sdnn", "hr_mean"], "is_stressed")

    report(df, "p_emotion_eda", "EMOTION MODEL = EDA only")
    report(df, "p_emotion_eda_cardio", "EMOTION MODEL = EDA + HR/HRV")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[["subject", "label", "condition", "p_physio", "p_emotion_eda", "p_emotion_eda_cardio"]].to_csv(OUT, index=False)
    print(f"Saved per-window predictions to {OUT}")


if __name__ == "__main__":
    main()
