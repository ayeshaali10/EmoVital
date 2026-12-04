"""
Leave-One-Subject-Out (LOSO) evaluation on all subjects.

    python src/evaluate_loso.py                      # raw features
    python src/evaluate_loso.py <path to another csv>   # e.g. the normalised file

For each subject: train on the other 14, test on the one held out.
This is the honest number, because the model never saw that person.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/wesad_features_60s.csv")

EDA = ["eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range"]
CARDIO = ["hr_mean", "hr_std", "hrv_rmssd", "hrv_sdnn"]
TEMP = ["temp_mean", "temp_std", "temp_slope"]
MOTION = ["acc_magnitude_mean", "acc_magnitude_std"]

# name -> (feature columns, target column)
EXPERIMENTS = {
    "Emotion | EDA only": (EDA, "is_stressed"),
    "Emotion | EDA + HR/HRV (your current features)": (EDA + ["hrv_rmssd", "hrv_sdnn", "hr_mean"], "is_stressed"),
    "Physio  | heart + temp + motion -> arousal": (CARDIO + TEMP + MOTION, "physio_arousal"),
    "Physio  | heart + temp only (no motion)": (CARDIO + TEMP, "physio_arousal"),
    "Physio  | motion only": (MOTION, "physio_arousal"),
}


def run_loso(df, features, target):
    X, y, groups = df[features], df[target], df["subject"]
    rows = []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pos = int(y_train.sum())
        model = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            random_state=42, eval_metric="logloss",
            scale_pos_weight=(len(y_train) - pos) / max(pos, 1),   # classes are unbalanced (~22% stress)
        )
        model.fit(X.iloc[train_idx], y_train)
        prob = model.predict_proba(X.iloc[test_idx])[:, 1]
        pred = (prob >= 0.5).astype(int)
        both_classes = y_test.nunique() == 2                        # AUROC needs both classes present
        rows.append({
            "subject": groups.iloc[test_idx].iloc[0],
            "windows": len(test_idx),
            "positives": round(float(y_test.mean()), 2),
            "auroc": roc_auc_score(y_test, prob) if both_classes else np.nan,
            "f1": f1_score(y_test, pred, zero_division=0),
            "bal_acc": balanced_accuracy_score(y_test, pred),
        })
    out = pd.DataFrame(rows)
    out["_n"] = out["subject"].str[1:].astype(int)
    return out.sort_values("_n").drop(columns="_n").reset_index(drop=True)


def main():
    df = pd.read_csv(CSV)
    # Physiological target taken from the study protocol (not from a rule on the features):
    # stress (2) and amusement (3) = high arousal, baseline (1) and meditation (4) = low arousal.
    df["physio_arousal"] = df["label"].isin([2, 3]).astype(int)
    print(f"Using file: {CSV}")
    print(f"{len(df)} windows, {df.subject.nunique()} subjects -> {df.subject.nunique()}-fold LOSO\n")

    summary = []
    for name, (features, target) in EXPERIMENTS.items():
        res = run_loso(df, features, target)
        print("=" * 72)
        print(f"{name}   (target: {target}, {len(features)} features)")
        print(res.round(3).to_string(index=False))
        mean, std = res[["auroc", "f1", "bal_acc"]].mean(), res[["auroc", "f1", "bal_acc"]].std()
        summary.append({"experiment": name,
                        "AUROC": f"{mean.auroc:.3f} +/- {std.auroc:.3f}",
                        "F1": f"{mean.f1:.3f} +/- {std.f1:.3f}",
                        "balanced acc": f"{mean.bal_acc:.3f} +/- {std.bal_acc:.3f}"})
        print()

    print("=" * 72)
    print("SUMMARY (mean +/- std over held-out subjects; chance = AUROC 0.50, balanced acc 0.50)")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
