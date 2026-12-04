import json
import sys
from pathlib import Path
from typing import Optional, List
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Ensure root is in path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fusion import LateFusionEngine
from src.explain_shap import EmoVitalExplainer

# 1. Initialize FastAPI application
app = FastAPI(
    title="EmoVital Explainable RPM API",
    description=(
        "Two independent XGBoost models (physiological arousal and stress) fused into the "
        "Composite Patient Risk Index (CPRI), with per-window Tree-SHAP explanations. "
        "Scores are uncalibrated model outputs, not probabilities. Prototype, not for clinical use."
    ),
    version="1.2.0"
)

# 2. Ingest feature registry and initialise engines
MODELS_DIR = ROOT_DIR / "models"
FEATURE_SPEC_FILE = MODELS_DIR / "feature_lists.json"

if FEATURE_SPEC_FILE.exists():
    with open(FEATURE_SPEC_FILE, "r") as f:
        spec_data = json.load(f)
    PHYSIO_COLS = spec_data["physio"]["features"]
    EMOTION_COLS = spec_data["emotion"]["features"]
else:
    PHYSIO_COLS = [
        "hr_mean", "hr_std", "hrv_rmssd", "hrv_sdnn",
        "temp_mean", "temp_std", "temp_slope",
        "acc_magnitude_mean", "acc_magnitude_std"
    ]
    EMOTION_COLS = [
        "eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range",
        "hrv_rmssd", "hrv_sdnn", "hr_mean"
    ]

try:
    explainer = EmoVitalExplainer(models_dir=MODELS_DIR)
    fusion_engine = LateFusionEngine(w_physio=0.55, w_emotion=0.45)
except Exception as e:
    raise RuntimeError(f"Failed to initialize models or SHAP explainers: {e}")


# 3. Pydantic schema. All 14 window features are required: there are no silent defaults,
#    so a missing value returns a 422 error instead of a prediction on made-up numbers.
class VitalsTelemetryInput(BaseModel):
    subject_id: Optional[str] = Field(default=None, description="Optional patient identifier, echoed back in the response")
    # Heart rate and HRV
    hr_mean: float = Field(..., description="Mean heart rate over the 60 s window (bpm)")
    hr_std: float = Field(..., description="Heart rate standard deviation (bpm)")
    hrv_sdnn: float = Field(..., description="HRV SDNN (ms)")
    hrv_rmssd: float = Field(..., description="HRV RMSSD (ms)")
    # Electrodermal activity
    eda_mean: float = Field(..., description="Mean skin conductance (uS)")
    eda_std: float = Field(..., description="EDA standard deviation (uS)")
    eda_min: float = Field(..., description="EDA minimum (uS)")
    eda_max: float = Field(..., description="EDA maximum (uS)")
    eda_dynamic_range: float = Field(..., description="EDA maximum minus minimum (uS)")
    # Skin temperature
    temp_mean: float = Field(..., description="Mean skin temperature (deg C)")
    temp_std: float = Field(..., description="Skin temperature standard deviation (deg C)")
    temp_slope: float = Field(..., description="Skin temperature slope (deg C per minute)")
    # Accelerometer
    acc_magnitude_mean: float = Field(..., description="Mean accelerometer magnitude")
    acc_magnitude_std: float = Field(..., description="Accelerometer magnitude standard deviation")


class SHAPContribution(BaseModel):
    feature: str = Field(description="Feature name")
    value: float = Field(description="Feature value for this window")
    shap_value: float = Field(description="Tree-SHAP attribution in log-odds (positive raises the score)")


class TelemetryResponse(BaseModel):
    subject_id: Optional[str] = None
    physio_arousal_score: float = Field(description="Physiological arousal score, 0 to 1 (uncalibrated)")
    stress_score: float = Field(description="Stress score, 0 to 1 (uncalibrated)")
    cpri_score: float = Field(description="Composite Patient Risk Index: 0.55 x physiological + 0.45 x stress")
    triage_level: str
    triage_color: str
    alert_type: str
    suppressed_false_alarm: bool = Field(description="True when the shield fired (arousal without stress, capped at Level 2)")
    recommendation: str
    top_physio_drivers: List[SHAPContribution]
    top_stress_drivers: List[SHAPContribution]


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "EmoVital RPM Backend",
        "architecture": "Two XGBoost models with late fusion (CPRI) and Tree-SHAP",
        "trained_on": spec_data.get("trained_on", "wesad_features_60s.csv") if FEATURE_SPEC_FILE.exists() else "raw_features",
        "endpoints": ["/docs", "/predict"]
    }


@app.post("/predict", response_model=TelemetryResponse)
def predict_patient_window(telemetry: VitalsTelemetryInput):
    # Support Pydantic v1 and v2
    payload = telemetry.model_dump() if hasattr(telemetry, "model_dump") else telemetry.dict()
    df_window = pd.DataFrame([payload])

    try:
        # Dual-branch inference
        p_physio = float(explainer.physio_model.predict_proba(df_window[PHYSIO_COLS])[0, 1])
        p_emotion = float(explainer.emotion_model.predict_proba(df_window[EMOTION_COLS])[0, 1])

        # Late-fusion assessment
        fusion_out = fusion_engine.evaluate(p_physio=p_physio, p_emotion=p_emotion)

        # Local SHAP attribution
        shap_explanations = explainer.explain_instance(df_window, PHYSIO_COLS, EMOTION_COLS)

        return TelemetryResponse(
            subject_id=telemetry.subject_id,
            physio_arousal_score=round(p_physio, 4),
            stress_score=round(p_emotion, 4),
            cpri_score=fusion_out.cpri_score,
            triage_level=fusion_out.triage_level,
            triage_color=fusion_out.triage_color,
            alert_type=fusion_out.alert_type,
            suppressed_false_alarm=fusion_out.suppressed_false_alarm,
            recommendation=fusion_out.action_recommendation,
            top_physio_drivers=[SHAPContribution(**item) for item in shap_explanations["physio_explanations"][:3]],
            top_stress_drivers=[SHAPContribution(**item) for item in shap_explanations["emotion_explanations"][:3]]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")