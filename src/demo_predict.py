"""
Multi-condition demo using the REAL trained models and the REAL fusion engine.

    python src/demo_predict.py          # patient S2
    python src/demo_predict.py S9       # any other subject

The features and the data file come from models/feature_lists.json, so they always
match the models. For each condition it shows the MIDDLE window of that condition
(a fixed rule: it avoids the settling period at the start and any cherry-picking).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.fusion import LateFusionEngine

MODELS = ROOT / "models"
CONDITIONS = [
    (1, "Baseline (calm / rest)"),
    (3, "Amusement (aroused, not stressed)"),
    (2, "Acute stress"),
    (4, "Meditation (recovery)"),
]


def run_demo(subject: str):
    spec_path = MODELS / "feature_lists.json"
    if not spec_path.exists():
        raise SystemExit("models/feature_lists.json not found. Run src/train_final_models.py first.")
    spec = json.loads(spec_path.read_text())

    data_path = ROOT / "data" / "processed" / spec["trained_on"]
    if not data_path.exists():
        raise SystemExit(f"{data_path} not found. The models were trained on {spec['trained_on']}.")
    df = pd.read_csv(data_path)
    if subject not in set(df["subject"]):
        raise SystemExit(f"Subject {subject} not found. Available: {sorted(set(df['subject']))}")

    physio = joblib.load(MODELS / "physio_xgb.joblib")
    emotion = joblib.load(MODELS / "emotion_xgb.joblib")
    engine = LateFusionEngine()

    print("\n" + "=" * 70)
    print("        EMOVITAL DUAL-MODEL + LATE-FUSION DEMO")
    print(f" Models:  physio_xgb.joblib | emotion_xgb.joblib   (trained on {spec['trained_on']})")
    print(f" Patient: {subject}   |   one middle window per condition")
    print("=" * 70)

    for i, (label, name) in enumerate(CONDITIONS, start=1):
        rows = df[(df["subject"] == subject) & (df["label"] == label)]
        if rows.empty:
            print(f"\n[Case {i}] {name}: no windows for {subject}")
            continue
        sample = rows.iloc[[len(rows) // 2]]

        p_physio = float(physio.predict_proba(sample[spec["physio"]["features"]])[0, 1])
        p_emotion = float(emotion.predict_proba(sample[spec["emotion"]["features"]])[0, 1])
        out = engine.evaluate(p_physio=p_physio, p_emotion=p_emotion)

        print(f"\n[Case {i}] {name}")
        print(f"  Telemetry:  HR {sample['hr_mean'].iloc[0]:.1f} bpm | RMSSD {sample['hrv_rmssd'].iloc[0]:.1f} ms | "
              f"EDA {sample['eda_mean'].iloc[0]:.2f} uS | temp {sample['temp_mean'].iloc[0]:.1f} C | "
              f"movement (acc std) {sample['acc_magnitude_std'].iloc[0]:.3f}")
        print(f"  Scores:     physiological arousal {p_physio:.2f} | stress {p_emotion:.2f}   ->  CPRI {out.cpri_score:.2f}")
        print(f"  Fusion:     [{out.triage_color}] {out.triage_level} - {out.alert_type}"
              f"{'  (shield active)' if out.suppressed_false_alarm else ''}")
        print(f"  Guidance:   {out.action_recommendation}")

    print("\n" + "=" * 70)
    print("Note: these windows come from subjects the final models were trained on.")
    print("Reported performance is the leave-one-subject-out result (src/evaluate_loso.py).")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_demo(sys.argv[1] if len(sys.argv) > 1 else "S2")