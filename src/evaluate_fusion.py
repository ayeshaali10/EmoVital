"""
Honest evaluation of the fusion engine on leave-one-subject-out predictions.

    python src/evaluate_fusion.py

Needs data/processed/oof_predictions.csv (made by decoupling_check.py on the RAW features)
and data/processed/wesad_features_60s.csv. It runs your real src/fusion.py on every window,
so any threshold you change there shows up here.
"""
from pathlib import Path

import pandas as pd

from fusion import LateFusionEngine

OOF = Path("data/processed/oof_predictions.csv")
FEATURES = Path("data/processed/wesad_features_60s.csv")
CONDITIONS = ["baseline", "stress", "amusement", "meditation"]
ALERTS = ["NORMAL STATUS", "MODERATE RISK", "AROUSAL WITHOUT STRESS", "ELEVATED RISK", "COMPOUND EMERGENCY"]
EMOTION_COL = "p_emotion_eda_cardio"          # the emotion model that is actually shipped


def pct(x):
    return (100 * x).round(0).astype(int)


def main():
    oof = pd.read_csv(OOF)
    feats = pd.read_csv(FEATURES)
    same = (len(oof) == len(feats) and (oof["subject"].values == feats["subject"].values).all()
            and (oof["label"].values == feats["label"].values).all())
    if not same:
        raise SystemExit("oof_predictions.csv and wesad_features_60s.csv don't line up row by row. "
                         "Re-run decoupling_check.py on the raw features (no file argument).")

    engine = LateFusionEngine()
    out = [engine.evaluate(p, e) for p, e in zip(oof["p_physio"], oof[EMOTION_COL])]
    df = oof.assign(alert=[o.alert_type for o in out], shielded=[o.suppressed_false_alarm for o in out])
    df["physio_alone_alerts"] = df["p_physio"] >= 0.60
    print(f"{len(df)} windows from {df.subject.nunique()} held-out subjects\n")

    print("=" * 78)
    print("1. WHAT THE FUSION ENGINE SAYS, by condition (% of windows)")
    tab = pd.crosstab(df["condition"], df["alert"], normalize="index").reindex(columns=ALERTS, fill_value=0).loc[CONDITIONS]
    print(pct(tab).to_string())

    print("\n" + "=" * 78)
    print("2. THE GUARDRAIL: benefit (amusement) versus cost (stress)")
    g = df.groupby("condition").agg(windows=("alert", "size"),
                                    physio_alone_would_alert=("physio_alone_alerts", "mean"),
                                    shielded=("shielded", "mean")).loc[CONDITIONS]
    g["shielded_share_of_those_alerts"] = (df.groupby("condition").apply(
        lambda d: d["shielded"].sum() / max(d["physio_alone_alerts"].sum(), 1), include_groups=False)).loc[CONDITIONS]
    print(g.assign(physio_alone_would_alert=pct(g["physio_alone_would_alert"]), shielded=pct(g["shielded"]),
                   shielded_share_of_those_alerts=pct(g["shielded_share_of_those_alerts"])).to_string())
    print("(columns are %, except windows)")

    print("\n" + "=" * 78)
    print("2b. WHAT THE SHIELD REALLY CHANGES: alerts at Level 3 or 4, with and without it")
    df["cpri"] = [o.cpri_score for o in out]
    df["level3_avoided"] = df["shielded"] & (df["cpri"] >= 0.65)     # shielded windows that would otherwise have been Level 3
    df["level34_with"] = df["alert"].isin(["COMPOUND EMERGENCY", "ELEVATED RISK"])
    df["level34_without"] = df["level34_with"] | df["level3_avoided"]
    c = df.groupby("condition").agg(windows=("alert", "size"), shield_fires=("shielded", "mean"),
                                    level34_with_shield=("level34_with", "mean"),
                                    level34_without_shield=("level34_without", "mean")).loc[CONDITIONS]
    print(c.assign(shield_fires=pct(c["shield_fires"]), level34_with_shield=pct(c["level34_with_shield"]),
                   level34_without_shield=pct(c["level34_without_shield"])).to_string())
    print("(columns are % of windows, except windows. A shielded window that would not have reached Level 3 anyway")
    print(" is only relabelled, not suppressed.)")

    print("\n" + "=" * 78)
    print("3. EMERGENCIES (Level 4) and alerts at rest")
    emerg = df["alert"] == "COMPOUND EMERGENCY"
    print(f"Level 4 on stress windows (capture):             {emerg[df.condition == 'stress'].mean():.0%}")
    print(f"Level 4 on non-stress windows (false emergency): {emerg[df.condition != 'stress'].mean():.0%}")
    rest = df["condition"].isin(["baseline", "meditation"])
    high = df["alert"].isin(["COMPOUND EMERGENCY", "ELEVATED RISK"])
    print(f"Level 3 or 4 at rest (baseline + meditation):    {high[rest].mean():.0%}")

    print("\n" + "=" * 78)
    print("4. HOW SENSITIVE IS THE SHIELD TO ITS THRESHOLDS? (shield rule only, % of windows shielded)")
    rows = []
    for a in (0.5, 0.6, 0.7):
        for b in (0.35, 0.45, 0.55):
            s = (df["p_physio"] >= a) & (df[EMOTION_COL] < b)
            rows.append({"physio >=": a, "emotion <": b,
                         "amusement": round(100 * s[df.condition == "amusement"].mean()),
                         "stress (cost)": round(100 * s[df.condition == "stress"].mean()),
                         "baseline": round(100 * s[df.condition == "baseline"].mean())})
    print(pd.DataFrame(rows).to_string(index=False))
    print("(your current setting is physio >= 0.6, emotion < 0.45)")

    print("\n" + "=" * 78)
    print("5. ARE THE SCORES REAL PROBABILITIES?")
    print(f"physio : average score {df['p_physio'].mean():.2f}  vs  real arousal rate {df['label'].isin([2, 3]).mean():.2f}")
    print(f"emotion: average score {df[EMOTION_COL].mean():.2f}  vs  real stress rate {(df['label'] == 2).mean():.2f}")
    print("(scores well above the real rate mean class weighting inflated them; call them scores, not probabilities)")


if __name__ == "__main__":
    main()