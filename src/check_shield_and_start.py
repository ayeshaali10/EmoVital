"""Parked checks for EmoVital.

1. Find the windows where the shield fires (physiological >= 0.60 and stress < 0.45),
   and show which dashboard filter and slider position reaches each S2 window.
2. Check whether stress scores are high at the start of each recording while the
   patient is at baseline (possible sensor-settling effect).

Run from the project root:  python src/check_shield_and_start.py
All results are in-sample (models trained on all 15 subjects).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fusion import LateFusionEngine
from src.explain_shap import EmoVitalExplainer

LABELS = {1: "Baseline", 2: "Stress", 3: "Amusement", 4: "Meditation"}

ex = EmoVitalExplainer(models_dir=ROOT_DIR / "models")
eng = LateFusionEngine()
df = pd.read_csv(ROOT_DIR / "data" / "processed" / "wesad_features_60s.csv")

frames = []
for subj, d in df.groupby("subject", sort=True):
    d = d.reset_index(drop=True)
    d["window"] = range(len(d))
    d["physio"] = ex.physio_model.predict_proba(d[ex.physio_cols])[:, 1]
    d["stress"] = ex.emotion_model.predict_proba(d[ex.emotion_cols])[:, 1]
    res = [eng.evaluate(float(a), float(b)) for a, b in zip(d["physio"], d["stress"])]
    d["shield"] = [r.suppressed_false_alarm for r in res]
    d["cpri"] = [r.cpri_score for r in res]
    d["alert"] = [r.alert_type for r in res]
    d["condition"] = d["label"].map(LABELS)
    d["filter_pos"] = d.groupby("label").cumcount()  # slider position inside the condition filter
    frames.append(d)
all_w = pd.concat(frames, ignore_index=True)

# ------------------------------------------------------------------
# 1. Shield windows
# ------------------------------------------------------------------
print("=" * 70)
print("1. SHIELD WINDOWS (physiological >= 0.60 and stress < 0.45)")
print("=" * 70)
s2 = all_w[all_w["subject"].astype(str) == "S2"]
s2_shield = s2[s2["shield"]]
print(f"S2: {len(s2_shield)} shield window(s) out of {len(s2)}")
if len(s2_shield):
    print("Dashboard: Patient S2, set 'Show windows from' and the slider to:")
    for _, r in s2_shield.iterrows():
        print(f"  window #{int(r['window'])} | condition {r['condition']} | "
              f"filter = {r['condition']}, slider = {int(r['filter_pos'])} | "
              f"physio {r['physio']:.2f}, stress {r['stress']:.2f}, CPRI {r['cpri']:.2f} | {r['alert']}")
else:
    print("No shield window for S2. Try another subject below.")

print("\nShield windows per subject (all conditions):")
print(all_w.groupby("subject")["shield"].sum().to_string())

# ------------------------------------------------------------------
# 2. Start-of-recording check
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. START OF RECORDING: stress score on early baseline windows")
print("=" * 70)
rows = []
for subj, d in all_w.groupby("subject", sort=True):
    base = d[d["label"] == 1]
    if len(base) < 10:
        continue
    first5 = base.head(5)
    rest = base.iloc[5:]
    rows.append({
        "subject": subj,
        "first5_stress": first5["stress"].mean(),
        "rest_stress": rest["stress"].mean(),
        "first5_eda": first5["eda_mean"].mean(),
        "rest_eda": rest["eda_mean"].mean(),
        "first5_alerts_L3+": int(first5["alert"].isin(["ELEVATED RISK", "COMPOUND EMERGENCY"]).sum()),
    })
start = pd.DataFrame(rows).round(2)
print(start.to_string(index=False))
higher = int((start["first5_stress"] > start["rest_stress"]).sum())
print(f"\nSubjects whose first 5 baseline windows score higher stress than the rest of baseline: "
      f"{higher} of {len(start)}")
print(f"Mean stress score, first 5 baseline windows: {start['first5_stress'].mean():.2f}")
print(f"Mean stress score, rest of baseline:         {start['rest_stress'].mean():.2f}")
print("\nNote: in-sample, 15 subjects. A consistent gap suggests a start-up effect;")
print("a gap in only a few subjects suggests it is subject-specific.")
