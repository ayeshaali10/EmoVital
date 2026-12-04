# EmoVital: Explainable AI Framework for Remote Patient Monitoring

An end-to-end, explainable remote patient monitoring (RPM) framework that fuses physiological instability risk prediction with emotion-aware behavioral stress monitoring using multimodal wearable sensor data.

**Author:** Ayesha Ali  
**Institution:** Alliance School of Advanced Computing, Alliance University, Bengaluru

---

## Overview

Traditional Remote Patient Monitoring (RPM) systems evaluate physiological vitals in isolation, often missing acute psychological stress and affective shifts that precede physiological deterioration. **EmoVital** addresses this gap through a dual-model machine learning pipeline with real-time local explainability:

1. **Multimodal Window Preprocessing:** Segments wearable sensor streams (ECG/BVP, EDA, respiration, skin temperature) from the **WESAD** dataset into 60-second overlapping windows (30s step, 14 engineered features) with subject-specific baseline normalization.
2. **Dual XGBoost Classifiers:** Trains two specialized XGBoost models—one for **physiological arousal risk** and one for **emotion-aware stress detection**—validated via 15-fold Leave-One-Subject-Out (LOSO) cross-validation to prevent subject data leakage.
3. **Late-Fusion Risk Engine (CPRI):** Combines probabilistic outputs from both models into a **Composite Patient Risk Index (CPRI)** with four-level clinical triage alerting and false-alarm suppression.
4. **Local Explainability (Tree-SHAP):** Computes per-window SHAP feature attributions in real time, highlighting the exact physiological and behavioral drivers behind each alert.

---

## Tech Stack

* **Machine Learning & Explainability:** Python 3.11, XGBoost, Scikit-Learn, SHAP, Pandas, NumPy, SciPy
* **Backend Inference API:** FastAPI, Uvicorn, Pydantic
* **Clinical Dashboard:** Streamlit, Plotly, ReportLab (PDF clinical notes)
* **Deployment:** Single-container Docker (python:3.11-slim)

---

## Quick Start

### Option 1: Run with Docker (Recommended)

`ash
docker build -t emovital-app .
docker run -d -p 8000:8000 -p 8501:8501 --name emovital_run emovital-app
`

* **Streamlit Clinical Dashboard:** http://localhost:8501
* **FastAPI Swagger Documentation:** http://localhost:8000/docs

### Option 2: Run Locally

`ash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000
streamlit run app/dashboard.py
`

---

## Dataset Note

This prototype is trained and evaluated on the **WESAD (Wearable Stress and Affect Detection)** dataset (15 subjects). Raw dataset files are excluded from version control via .gitignore.
