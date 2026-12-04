import json
from pathlib import Path
from typing import Dict, Any, List
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

# Resolve paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_PATH = ROOT_DIR / "data" / "processed" / "wesad_features_60s.csv"
REPORTS_DIR = ROOT_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class EmoVitalExplainer:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)

        # Load feature list spec
        spec_file = self.models_dir / "feature_lists.json"
        if spec_file.exists():
            with open(spec_file, "r") as f:
                specs = json.load(f)
            self.physio_cols = specs["physio"]["features"]
            self.emotion_cols = specs["emotion"]["features"]
        else:
            self.physio_cols = [
                "hr_mean", "hr_std", "hrv_rmssd", "hrv_sdnn",
                "temp_mean", "temp_std", "temp_slope",
                "acc_magnitude_mean", "acc_magnitude_std"
            ]
            self.emotion_cols = [
                "eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range",
                "hrv_rmssd", "hrv_sdnn", "hr_mean"
            ]

        # Load trained XGBoost models
        self.physio_model = joblib.load(self.models_dir / "physio_xgb.joblib")
        self.emotion_model = joblib.load(self.models_dir / "emotion_xgb.joblib")

        # Initialize TreeExplainers (default output for XGBoost is raw log-odds)
        self.physio_explainer = shap.TreeExplainer(self.physio_model)
        self.emotion_explainer = shap.TreeExplainer(self.emotion_model)

    def explain_instance(
        self,
        df_window: pd.DataFrame,
        physio_cols: List[str] = None,
        emotion_cols: List[str] = None
    ) -> Dict[str, Any]:
        p_cols = physio_cols or self.physio_cols
        e_cols = emotion_cols or self.emotion_cols

        X_physio = df_window[p_cols]
        X_emotion = df_window[e_cols]

        # Compute SHAP values
        shap_physio = self.physio_explainer.shap_values(X_physio)
        shap_emotion = self.emotion_explainer.shap_values(X_emotion)

        # Handle dimensional output differences across SHAP versions
        if isinstance(shap_physio, list):
            sv_p = shap_physio[1][0] if len(shap_physio) > 1 else shap_physio[0][0]
        elif len(shap_physio.shape) == 2:
            sv_p = shap_physio[0]
        else:
            sv_p = shap_physio

        if isinstance(shap_emotion, list):
            sv_e = shap_emotion[1][0] if len(shap_emotion) > 1 else shap_emotion[0][0]
        elif len(shap_emotion.shape) == 2:
            sv_e = shap_emotion[0]
        else:
            sv_e = shap_emotion

        # Format local explanations sorted by absolute impact (values in log-odds)
        p_drivers = [
            {"feature": col, "value": round(float(X_physio[col].values[0]), 4), "shap_value": round(float(val), 4)}
            for col, val in zip(p_cols, sv_p)
        ]
        p_drivers = sorted(p_drivers, key=lambda x: abs(x["shap_value"]), reverse=True)

        e_drivers = [
            {"feature": col, "value": round(float(X_emotion[col].values[0]), 4), "shap_value": round(float(val), 4)}
            for col, val in zip(e_cols, sv_e)
        ]
        e_drivers = sorted(e_drivers, key=lambda x: abs(x["shap_value"]), reverse=True)

        return {
            "physio_explanations": p_drivers,
            "emotion_explanations": e_drivers
        }

    def generate_global_summary_plots(self, df_data: pd.DataFrame):
        X_physio = df_data[self.physio_cols]
        X_emotion = df_data[self.emotion_cols]

        # Physiological arousal summary plot
        plt.figure(figsize=(10, 6))
        shap_p = self.physio_explainer(X_physio)
        shap.summary_plot(shap_p, X_physio, show=False)
        plt.title("EmoVital: Physiological Arousal Model, SHAP Feature Attributions", fontsize=12)
        plt.xlabel("SHAP value (log-odds)")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_physio_summary.png", dpi=200)
        plt.close()

        # Stress summary plot
        plt.figure(figsize=(10, 6))
        shap_e = self.emotion_explainer(X_emotion)
        shap.summary_plot(shap_e, X_emotion, show=False)
        plt.title("EmoVital: Stress Model, SHAP Feature Attributions", fontsize=12)
        plt.xlabel("SHAP value (log-odds)")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_emotion_summary.png", dpi=200)
        plt.close()

        print(f"Saved global SHAP summary plots to: {REPORTS_DIR}")


if __name__ == "__main__":
    explainer = EmoVitalExplainer()
    print("EmoVitalExplainer initialized successfully.")

    if DATA_PATH.exists():
        df_raw = pd.read_csv(DATA_PATH)
        sample = df_raw.iloc[[0]]
        local_res = explainer.explain_instance(sample)

        print("\n--- Local SHAP Test Instance (First Window) ---")
        print("Top 3 Physiological Drivers:")
        for item in local_res["physio_explanations"][:3]:
            print(f"  - {item['feature']}: {item['value']} -> SHAP {item['shap_value']:+.4f}")

        print("Top 3 Stress Drivers:")
        for item in local_res["emotion_explanations"][:3]:
            print(f"  - {item['feature']}: {item['value']} -> SHAP {item['shap_value']:+.4f}")

        print("\nRegenerating global SHAP plots (all windows)...")
        explainer.generate_global_summary_plots(df_raw)
    else:
        print(f"Data file not found at {DATA_PATH}")