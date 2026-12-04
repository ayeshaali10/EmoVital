"""
Train the two final models on ALL subjects (raw features) and save them.

    python src/train_final_models.py                      # raw features (recommended)
    python src/train_final_models.py <path to a csv>      # e.g. the centred file

Their real performance is the leave-one-subject-out result from evaluate_loso.py.
Accuracy on the data they were trained on would be meaningless, so it is not reported.
An existing models/ folder is backed up to models/backup_milestone/ the first time.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/wesad_features_60s.csv")
MODELS = Path("models")

EDA = ["eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range"]
CARDIO = ["hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd"]   # this order matches demo_predict / dashboard / the documentation
TEMP = ["temp_mean", "temp_std", "temp_slope"]
MOTION = ["acc_magnitude_mean", "acc_magnitude_std"]

SPECS = {
    "emotion": {"features": EDA + ["hrv_rmssd", "hrv_sdnn", "hr_mean"], "target": "is_stressed"},
    "physio": {"features": CARDIO + TEMP + MOTION, "target": "physio_arousal"},
}


def main():
    print(f"Using file: {CSV}")
    df = pd.read_csv(CSV)
    df["physio_arousal"] = df["label"].isin([2, 3]).astype(int)    # stress or amusement = high arousal
    MODELS.mkdir(exist_ok=True)

    backup = MODELS / "backup_milestone"
    old = list(MODELS.glob("*.joblib"))
    if old and not backup.exists():
        backup.mkdir()
        for f in old:
            shutil.copy(f, backup / f.name)
        print(f"Backed up {len(old)} old model file(s) to {backup}\n")

    for name, spec in SPECS.items():
        X, y = df[spec["features"]], df[spec["target"]]
        pos = int(y.sum())
        print(f"{name}: target '{spec['target']}', positive rate {y.mean():.1%}")
        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42,
                              eval_metric="logloss", scale_pos_weight=(len(y) - pos) / max(pos, 1))
        model.fit(X, y)
        joblib.dump(model, MODELS / f"{name}_xgb.joblib")

        print(f"{name}: trained on {len(df)} windows from {df.subject.nunique()} subjects "
              f"({pos} positive) -> models/{name}_xgb.joblib")
        top = pd.Series(model.feature_importances_, index=spec["features"]).sort_values(ascending=False).head(5)
        print("  most used features:", ", ".join(f"{k} ({v:.2f})" for k, v in top.items()))

    (MODELS / "feature_lists.json").write_text(json.dumps({"trained_on": CSV.name, **SPECS}, indent=2))
    print("\nSaved models/feature_lists.json (the exact feature order each model expects).")


if __name__ == "__main__":
    main()