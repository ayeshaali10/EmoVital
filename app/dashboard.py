import sys
import json
import os
from pathlib import Path
from types import SimpleNamespace
import requests

# Add project root to sys.path so 'src' can be imported
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.fusion import LateFusionEngine
from src.explain_shap import EmoVitalExplainer


# ==========================================
# 1. Page configuration & API URL
# ==========================================
API_URL = os.getenv("EMOVITAL_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="EmoVital | Patient Monitoring",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design tokens (one place to restyle everything)
BG = "#0B1120"
SURFACE = "#111A2E"
SURFACE_2 = "#16213A"
BORDER = "rgba(148, 163, 184, 0.14)"
TEXT = "#F1F5F9"
MUTED = "#8FA0B8"
TEAL = "#2DD4BF"
VIOLET = "#A78BFA"
GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#F87171"

TRIAGE = {
    "GREEN": {"color": GREEN, "label": "Stable"},
    "YELLOW": {"color": AMBER, "label": "Monitor closely"},
    "ORANGE": {"color": "#FB923C", "label": "Needs attention"},
    "RED": {"color": RED, "label": "Critical"},
}

IN_SAMPLE_NOTE = (
    "In-sample demonstration: the final models were trained on all 15 subjects. "
    "Reported performance comes from leave-one-subject-out evaluation only."
)


def html(markup: str):
    """Render HTML safely without indentation-based code block escaping."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def show_chart(fig, key=None):
    """Version-proof plotly rendering."""
    try:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def build_note_pdf(d):
    """Create a one-page PDF clinical summary and return it as bytes."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ink, muted, teal = colors.HexColor("#0B1120"), colors.HexColor("#64748B"), colors.HexColor("#0F9E8E")
    title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=20, textColor=ink, leading=24)
    sub = ParagraphStyle("s", fontName="Helvetica", fontSize=9.5, textColor=muted, leading=13)
    h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11, textColor=teal, spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=10, textColor=ink, leading=14)
    cell = ParagraphStyle("c", fontName="Helvetica", fontSize=10, textColor=ink, leading=13)
    cell_b = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold")

    def p(text, style=cell):
        return Paragraph(escape(str(text)), style)

    def table(rows, widths):
        t = Table([[p(a, cell_b), p(b)] for a, b in rows], colWidths=widths)
        t.setStyle(TableStyle([
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#F1F5F9"), colors.white]),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ]))
        return t

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="EmoVital Clinical Summary", author="EmoVital")
    w = [60 * mm, 110 * mm]
    story = [
        Paragraph("EmoVital", title),
        Paragraph("Clinical encounter summary", sub),
        Spacer(1, 4 * mm),
        Paragraph("Overview", h),
        table([
            ("Patient", d["patient"]),
            ("Time window", d["window"]),
            ("Condition", d["condition"]),
            ("Triage level", d["triage"]),
            ("Alert", d["alert"]),
            ("CPRI", d["cpri"]),
            ("Arousal without stress (shield)", d["suppressed"]),
        ], w),
        Paragraph("Vital signs", h),
        table([
            ("Heart rate (mean / variation)", d["hr"]),
            ("HRV (RMSSD / SDNN)", d["hrv"]),
            ("Skin conductance (mean / range)", d["eda"]),
            ("Skin temperature (mean / trend)", d["temp"]),
        ], w),
        Paragraph("Main contributing signals", h),
        table([
            ("Physiological arousal", d["phys_driver"]),
            ("Stress", d["emo_driver"]),
        ], w),
        Paragraph("Recommended action", h),
        Paragraph(escape(str(d["action"])), body),
        Spacer(1, 10 * mm),
        Paragraph("Generated by the EmoVital prototype for demonstration purposes (in-sample, "
                  "models trained on all 15 subjects). Not a medical device and not for clinical use.", sub),
    ]
    doc.build(story)
    return buf.getvalue()


# ==========================================
# 2. Styling
# ==========================================
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Manrope', sans-serif;
}}
.stApp {{
    background: {BG};
    color: {TEXT};
}}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}

section[data-testid="stSidebar"] {{
    background: {SURFACE};
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{ color: {TEXT}; }}

h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}

/* Header */
.app-header {{
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 24px;
    flex-wrap: wrap;
}}
.app-title {{
    font-size: 3.4rem !important;
    font-weight: 800 !important;
    line-height: 1.05 !important;
    letter-spacing: -0.03em !important;
    margin: 0 !important;
    padding: 0 !important;
    color: {TEXT} !important;
}}
.app-title span {{ color: {TEAL} !important; }}
.app-sub {{ color: {MUTED}; font-size: 1rem; margin: 6px 0 0 0; }}
.chip-row {{
    display: flex;
    flex-wrap: nowrap;
    gap: 10px;
    padding-bottom: 6px;
}}

.chip {{
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    color: {TEXT};
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    white-space: nowrap;
}}

/* Status banner */
.status {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 18px 22px;
    border-radius: 16px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    margin: 18px 0 22px 0;
}}
.status-left {{ display: flex; align-items: center; gap: 16px; }}
.status-dot {{
    width: 14px; height: 14px; border-radius: 50%;
    animation: beat 2s ease-in-out infinite;
}}
@keyframes beat {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.25); opacity: 0.7; }}
}}
.status-kicker {{ font-size: 0.85rem; color: {MUTED}; font-weight: 600; }}
.status-title {{ font-size: 1.35rem; font-weight: 800; color: {TEXT}; margin-top: 2px; }}
.status-right {{ text-align: right; }}
.status-score {{ font-size: 1.6rem; font-weight: 800; }}
.status-note {{ font-size: 0.82rem; color: {MUTED}; }}
.shield {{
    display: inline-block;
    margin-bottom: 6px;
    padding: 4px 10px;
    border-radius: 8px;
    font-size: 0.78rem;
    font-weight: 600;
    color: {TEAL};
    background: rgba(45, 212, 191, 0.12);
}}

/* Vital cards */
.vital {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 18px 20px;
    height: 100%;
    min-height: 150px;
}}
.vital-top {{ display: flex; align-items: center; gap: 10px; }}
.vital-icon {{
    width: 34px; height: 34px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem;
}}
.vital-label {{ font-size: 0.88rem; font-weight: 600; color: {MUTED}; }}
.vital-value {{
    font-size: 2rem; font-weight: 800; color: {TEXT};
    margin-top: 12px; font-variant-numeric: tabular-nums;
}}
.vital-unit {{ font-size: 0.95rem; font-weight: 500; color: {MUTED}; margin-left: 4px; }}
.vital-sub {{ font-size: 0.82rem; color: {MUTED}; margin-top: 4px; }}

/* Panels */
.panel {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 22px;
}}
.panel-title {{ font-size: 1.05rem; font-weight: 700; color: {TEXT}; margin: 0 0 4px 0; }}
.panel-sub {{ font-size: 0.85rem; color: {MUTED}; margin: 0 0 14px 0; }}
.big-number {{ font-size: 3rem; font-weight: 800; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.meter {{ height: 8px; border-radius: 999px; background: {SURFACE_2}; margin: 14px 0 18px 0; overflow: hidden; }}
.meter-fill {{ height: 100%; border-radius: 999px; }}
.directive {{
    padding: 14px 16px;
    border-radius: 12px;
    background: {SURFACE_2};
    font-size: 0.92rem;
    line-height: 1.55;
    color: {TEXT};
}}
.directive b {{ color: {MUTED}; font-weight: 600; }}

.section-title {{ font-size: 1.25rem; font-weight: 800; margin: 26px 0 2px 0; color: {TEXT}; }}
.section-sub {{ font-size: 0.88rem; color: {MUTED}; margin: 0 0 12px 0; }}

.gauge-title {{ text-align: center; font-size: 0.95rem; font-weight: 600; color: {MUTED}; margin-top: 6px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {SURFACE};
    border-radius: 16px;
}}

.plain-line {{
    padding: 12px 16px;
    margin: -8px 0 18px 0;
    border-radius: 12px;
    background: {SURFACE};
    border: 1px solid {BORDER};
    color: {MUTED};
    font-size: 0.92rem;
}}
.plain-line b {{ color: {TEXT}; }}

/* Tabs */
button[data-baseweb="tab"]:focus, button[data-baseweb="tab"]:focus-visible {{ outline: none; box-shadow: none; }}
button[data-baseweb="tab"] {{ font-weight: 600; color: {MUTED}; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {TEXT}; }}

/* Download button */
.stDownloadButton button {{
    background: {TEAL}; color: #04201C; font-weight: 700;
    border: none; border-radius: 10px; padding: 0.55rem 1.1rem;
}}
.stDownloadButton button:hover {{ background: #5EEAD4; color: #04201C; }}
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 3. Resource and data loaders
# ==========================================
@st.cache_resource
def load_assets():
    """Loaded for patient-wide trajectory scoring in Tab 2."""
    models_dir = ROOT_DIR / "models"
    explainer = EmoVitalExplainer(models_dir=models_dir)
    fusion_engine = LateFusionEngine(w_physio=0.55, w_emotion=0.45)
    return explainer, fusion_engine


@st.cache_data
def load_patient_stream():
    processed = ROOT_DIR / "data" / "processed"
    raw_path = processed / "wesad_features_60s.csv"
    if raw_path.exists():
        return pd.read_csv(raw_path), False
    return pd.read_csv(processed / "wesad_features_60s_center.csv"), True


explainer, fusion_engine = load_assets()
df_stream, IS_CENTERED = load_patient_stream()
SIGN = "+" if IS_CENTERED else ""

FEATURE_SPEC_PATH = ROOT_DIR / "models" / "feature_lists.json"
if FEATURE_SPEC_PATH.exists():
    with open(FEATURE_SPEC_PATH, "r") as f:
        specs = json.load(f)
    PHYSIO_COLS = specs["physio"]["features"]
    EMOTION_COLS = specs["emotion"]["features"]
else:
    acc_mean = "acc_mag_mean" if "acc_mag_mean" in df_stream.columns else "acc_magnitude_mean"
    acc_std = "acc_mag_std" if "acc_mag_std" in df_stream.columns else "acc_magnitude_std"
    PHYSIO_COLS = [
        "hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd",
        "temp_mean", "temp_std", "temp_slope",
        acc_mean, acc_std,
    ]
    EMOTION_COLS = [
        "eda_mean", "eda_std", "eda_min", "eda_max", "eda_dynamic_range",
        "hrv_rmssd", "hrv_sdnn", "hr_mean",
    ]


# ==========================================
# 4. Sidebar controls
# ==========================================
label_names = {1: "Baseline", 2: "Stress induction", 3: "Amusement", 4: "Meditation / recovery"}
condition_label_map = {"Baseline": 1, "Stress": 2, "Amusement": 3, "Meditation": 4}

with st.sidebar:
    html(
        f"""
        <div style="font-size:1.25rem; font-weight:800; color:{TEXT};">🩺 EmoVital</div>
        <div style="font-size:0.82rem; color:{MUTED}; margin-bottom:8px;">Choose a patient and a moment in their recording.</div>
        """
    )

    available_subjects = sorted(df_stream["subject"].unique())
    selected_subj = st.selectbox("Patient", available_subjects)

    subject_data = df_stream[df_stream["subject"] == selected_subj].reset_index(drop=True)
    subject_data["_pos"] = range(len(subject_data))

    condition_filter = st.selectbox("Show windows from", ["All conditions"] + list(condition_label_map.keys()))

    if condition_filter != "All conditions":
        filtered_data = subject_data[subject_data["label"] == condition_label_map[condition_filter]]
        if filtered_data.empty:
            st.warning(f"No {condition_filter.lower()} windows for this patient. Showing all.")
            filtered_data = subject_data
    else:
        filtered_data = subject_data

    filtered_data = filtered_data.reset_index(drop=True)

    max_w = max(0, len(filtered_data) - 1)
    if max_w > 0:
        window_idx = st.slider(
            "Time window (60 s windows, 30 s step)",
            min_value=0,
            max_value=max_w,
            value=0,
            key=f"win_{selected_subj}_{condition_filter}",
        )
    else:
        window_idx = 0
        st.caption("This selection has a single window.")

    current_window = filtered_data.iloc[[window_idx]]
    current_label = int(current_window["label"].values[0]) if "label" in current_window.columns else 0
    condition_name = label_names.get(current_label, "General observation")

    html(
        f"""
        <div style="font-size:0.82rem; color:{MUTED}; margin-top:14px; line-height:1.7;">
        Windows for patient: <b style="color:{TEXT};">{len(subject_data)}</b><br>
        In current filter: <b style="color:{TEXT};">{len(filtered_data)}</b><br>
        Now viewing: <b style="color:{TEXT};">#{window_idx} · {condition_name}</b><br>
        Backend: <code>{API_URL}</code>
        </div>
        """
    )


# ==========================================
# 5. Model inference via FastAPI HTTP Client
# ==========================================
def query_fastapi(row: pd.Series, subject_id: str):
    """Packages the 14 features and calls FastAPI POST /predict."""
    acc_m = float(row["acc_magnitude_mean"] if "acc_magnitude_mean" in row else row.get("acc_mag_mean", 0.0))
    acc_s = float(row["acc_magnitude_std"] if "acc_magnitude_std" in row else row.get("acc_mag_std", 0.0))

    payload = {
        "subject_id": str(subject_id),
        "hr_mean": float(row["hr_mean"]),
        "hr_std": float(row["hr_std"]),
        "hrv_sdnn": float(row["hrv_sdnn"]),
        "hrv_rmssd": float(row["hrv_rmssd"]),
        "eda_mean": float(row["eda_mean"]),
        "eda_std": float(row["eda_std"]),
        "eda_min": float(row["eda_min"]),
        "eda_max": float(row["eda_max"]),
        "eda_dynamic_range": float(row["eda_dynamic_range"]),
        "temp_mean": float(row["temp_mean"]),
        "temp_std": float(row["temp_std"]),
        "temp_slope": float(row["temp_slope"]),
        "acc_magnitude_mean": acc_m,
        "acc_magnitude_std": acc_s,
    }
    try:
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=3)
        if res.status_code == 200:
            return res.json(), None
        return None, f"FastAPI returned error {res.status_code}: {res.text}"
    except requests.exceptions.ConnectionError:
        return None, f"Could not connect to FastAPI server at {API_URL}. Is uvicorn running?"
    except Exception as e:
        return None, f"Request failed: {str(e)}"


# Send active window to FastAPI
api_data, api_err = query_fastapi(current_window.iloc[0], selected_subj)

if api_err:
    st.error(f"🚨 **FastAPI Backend Offline**: {api_err}")
    st.info("Run `uvicorn src.api:app --reload --port 8000` in your terminal to start the backend.")
    st.stop()

# Unpack response cleanly into fusion_res & local_shap so all downstream code works seamlessly
p_physio = float(api_data["physio_arousal_score"])
p_emotion = float(api_data["stress_score"])

fusion_res = SimpleNamespace(
    triage_color=api_data["triage_color"],
    triage_level=api_data["triage_level"],
    alert_type=api_data["alert_type"],
    cpri_score=float(api_data["cpri_score"]),
    suppressed_false_alarm=bool(api_data["suppressed_false_alarm"]),
    action_recommendation=api_data["recommendation"],
)

local_shap = {
    "physio_explanations": api_data["top_physio_drivers"],
    "emotion_explanations": api_data["top_stress_drivers"],
}

triage = TRIAGE.get(str(fusion_res.triage_color).upper(), TRIAGE["GREEN"])
accent = triage["color"]


# ==========================================
# 6. Header and status banner
# ==========================================
html(
    f"""
    <div class="app-header">
        <div>
            <h1 class="app-title">Emo<span>Vital</span></h1>
            <p class="app-sub">Remote patient monitoring that separates physiological arousal from emotional stress.</p>
        </div>
        <div class="chip-row">
            <span class="chip">Patient {selected_subj}</span>
            <span class="chip">{condition_name}</span>
            <span class="chip">Window {window_idx:03d}</span>
        </div>
    </div>
    """
)

shield = (
    '<div class="shield">🛡️ Arousal without stress (capped at Level 2)</div>'
    if fusion_res.suppressed_false_alarm
    else ""
)

html(
    f"""
    <div class="status" style="border-left: 5px solid {accent};">
        <div class="status-left">
            <div class="status-dot" style="background:{accent}; box-shadow: 0 0 12px {accent};"></div>
            <div>
                <div class="status-kicker">Triage level: {fusion_res.triage_level}</div>
                <div class="status-title">{str(fusion_res.alert_type).title()}</div>
            </div>
        </div>
        <div class="status-right">
            {shield}
            <div class="status-score" style="color:{accent};">{fusion_res.cpri_score:.2f}</div>
            <div class="status-note">Composite Patient Risk Index (CPRI)</div>
        </div>
    </div>
    """
)


# ==========================================
# 7. Vital signs
# ==========================================
hr_val = current_window["hr_mean"].values[0]
hr_std_val = current_window["hr_std"].values[0]
rmssd_val = current_window["hrv_rmssd"].values[0]
sdnn_val = current_window["hrv_sdnn"].values[0]
eda_val = current_window["eda_mean"].values[0]
eda_range = current_window["eda_dynamic_range"].values[0]
temp_val = current_window["temp_mean"].values[0]
temp_slope = current_window["temp_slope"].values[0]


def vital_card(icon, tint, label, value, unit, sub):
    return f"""
    <div class="vital">
        <div class="vital-top">
            <div class="vital-icon" style="background:{tint}22;">{icon}</div>
            <div class="vital-label">{label}</div>
        </div>
        <div class="vital-value">{value}<span class="vital-unit">{unit}</span></div>
        <div class="vital-sub">{sub}</div>
    </div>
    """


c1, c2, c3, c4 = st.columns(4)
with c1:
    html(vital_card("🫀", RED, "Heart rate", f"{hr_val:{SIGN}.1f}", "bpm", f"Variation: {hr_std_val:.1f} bpm"))
with c2:
    html(vital_card("💓", TEAL, "HRV", f"{rmssd_val:{SIGN}.1f}", "ms", f"SDNN: {sdnn_val:.1f} ms"))
with c3:
    html(vital_card("⚡", VIOLET, "Skin conductance", f"{eda_val:{SIGN}.2f}", "µS", f"Dynamic range: {eda_range:.2f} µS"))
with c4:
    html(vital_card("🌡️", AMBER, "Skin temperature", f"{temp_val:{SIGN}.2f}", "°C", f"Trend: {temp_slope:+.3f} °C/min"))

if IS_CENTERED:
    html('<div class="section-sub" style="margin-top:10px;">Vitals show the change from this patient\'s own baseline, so a + or - sign is expected.</div>')


# ==========================================
# 8. Risk gauges and recommendation
# ==========================================
def create_gauge(value, title, color_hex, threshold):
    """Gauge on a 0-1 score scale. The red tick marks the compound-emergency threshold."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ".2f", "font": {"size": 36, "family": "Manrope", "color": TEXT}},
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 1], "tickvals": [0, 1], "tickwidth": 0, "tickcolor": "rgba(0,0,0,0)",
                         "tickfont": {"color": MUTED, "size": 10}},
                "bar": {"color": color_hex, "thickness": 0.3},
                "bgcolor": SURFACE_2,
                "borderwidth": 0,
                "threshold": {"line": {"color": RED, "width": 3}, "thickness": 0.8, "value": threshold},
            },
        )
    )
    fig.update_layout(
        height=170,
        margin=dict(l=20, r=20, t=10, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Manrope", "color": TEXT},
    )
    return fig


html('<div class="section-title">Risk breakdown</div>'
     '<div class="section-sub">Two separate models score physiological arousal and stress '
     '(scores from 0 to 1, not calibrated probabilities). The red ticks mark the '
     'compound-emergency thresholds: 0.75 for arousal and 0.70 for stress.</div>')

col_left, col_right = st.columns([1.15, 0.85])

with col_left:
    with st.container(border=True):
        g1, g2 = st.columns(2)
        with g1:
            html('<div class="gauge-title">Physiological arousal</div>')
            show_chart(create_gauge(p_physio, "Physiological arousal", TEAL, 0.75), key="gauge_physio")
        with g2:
            html('<div class="gauge-title">Stress</div>')
            show_chart(create_gauge(p_emotion, "Stress", VIOLET, 0.70), key="gauge_emotion")

with col_right:
    html(
        f"""
        <div class="panel">
            <div class="panel-title">Composite Patient Risk Index (CPRI)</div>
            <div class="panel-sub">Physiological and stress scores combined</div>
            <div class="big-number" style="color:{accent};">{fusion_res.cpri_score:.2f}</div>
            <div class="meter"><div class="meter-fill" style="width:{min(max(fusion_res.cpri_score, 0), 1) * 100:.1f}%; background:{accent};"></div></div>
            <div class="directive"><b>Recommended action</b><br>{fusion_res.action_recommendation}</div>
        </div>
        """
    )


# ==========================================
# 9. Explainability, trajectory, export
# ==========================================
def level(p):
    return "high" if p >= 0.75 else "moderate" if p >= 0.4 else "low"


summary_text = (
    f"In this window, physiological arousal is <b>{level(p_physio)}</b> ({p_physio:.2f}) "
    f"and stress is <b>{level(p_emotion)}</b> ({p_emotion:.2f})."
)
if fusion_res.suppressed_false_alarm:
    summary_text += " Arousal without stress: the shield capped this window at Level 2."
html(f'<div class="plain-line">💬 {summary_text}</div>')


@st.cache_data(show_spinner=False)
def compute_risk_series(subject_key, _df, _explainer, _fusion):
    """Score every window of one patient so the whole recording can be plotted."""
    pp = _explainer.physio_model.predict_proba(_df[PHYSIO_COLS])[:, 1]
    pe = _explainer.emotion_model.predict_proba(_df[EMOTION_COLS])[:, 1]
    rows = []
    for i, (a, b) in enumerate(zip(pp, pe)):
        r = _fusion.evaluate(float(a), float(b))
        rows.append({
            "window": i,
            "physical": float(a),
            "emotional": float(b),
            "composite": float(r.cpri_score),
            "alert": str(r.triage_color).upper() in ("RED", "ORANGE"),
            "suppressed": bool(r.suppressed_false_alarm),
            "label": int(_df["label"].iloc[i]) if "label" in _df.columns else 0,
        })
    return pd.DataFrame(rows)


risk_df = compute_risk_series(selected_subj, subject_data, explainer, fusion_engine)
current_pos = int(current_window["_pos"].iloc[0])


NICE = {
    "hr_mean": "Heart rate", "hr_std": "Heart rate variation",
    "hrv_rmssd": "HRV (RMSSD)", "hrv_sdnn": "HRV (SDNN)",
    "eda_mean": "EDA level", "eda_std": "EDA variation",
    "eda_min": "EDA minimum", "eda_max": "EDA peak",
    "eda_dynamic_range": "EDA range",
    "temp_mean": "Skin temp", "temp_std": "Temp variation", "temp_slope": "Temp trend",
    "acc_magnitude_mean": "Movement", "acc_magnitude_std": "Movement variation",
    "acc_mag_mean": "Movement", "acc_mag_std": "Movement variation",
}


def render_shap_chart(shap_list, title):
    if not shap_list:
        return None
    df_chart = pd.DataFrame(shap_list[:6]).sort_values(by="shap_value", ascending=True)
    df_chart["feature"] = df_chart["feature"].map(lambda f: NICE.get(f, f))
    colors = [RED if x > 0 else GREEN for x in df_chart["shap_value"]]
    lo, hi = min(0, df_chart["shap_value"].min()), max(0, df_chart["shap_value"].max())
    pad = max((hi - lo) * 0.3, 0.05)

    fig = go.Figure(
        go.Bar(
            x=df_chart["shap_value"],
            y=df_chart["feature"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{s:+.3f}" for s in df_chart["shap_value"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="Manrope", size=12, color=TEXT),
            customdata=df_chart["value"],
            hovertemplate="%{y}<br>Impact: %{x:+.3f}<br>Value: %{customdata:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT, family="Manrope")),
        xaxis=dict(range=[lo - pad, hi + pad], title="Impact on score, log-odds (red raises, green lowers)",
                   gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.4)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=50, t=45, b=40),
        height=320,
        font=dict(family="Manrope", color=MUTED),
        showlegend=False,
    )
    return fig


tab_why, tab_risk, tab_trend, tab_note = st.tabs(["Why this score", "Risk over time", "Vital signs timeline", "Clinical note"])

with tab_why:
    html('<div class="section-sub" style="margin-top:12px;">The top signals driving each score for this window (Tree-SHAP via FastAPI, in log-odds).</div>')
    s1, s2 = st.columns(2)
    with s1:
        fig = render_shap_chart(local_shap["physio_explanations"], "What is driving physiological arousal")
        if fig:
            show_chart(fig, key="shap_physio")
    with s2:
        fig = render_shap_chart(local_shap["emotion_explanations"], "What is driving stress")
        if fig:
            show_chart(fig, key="shap_emotion")

with tab_risk:
    html('<div class="section-sub" style="margin-top:12px;">How the scores changed across this patient\'s whole recording. Shaded bands show what the patient was doing, and the dashed line is the window you are viewing.</div>')

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        html(vital_card("📊", TEAL, "Windows scored", f"{len(risk_df)}", "", "Whole recording"))
    with k2:
        html(vital_card("🚨", RED, "Alerts raised", f"{int(risk_df['alert'].sum())}", "", "Level 3 or 4 (in-sample)"))
    with k3:
        html(vital_card("🛡️", GREEN, "Arousal without stress", f"{int(risk_df['suppressed'].sum())}", "", "Shield fired, capped at Level 2"))
    with k4:
        html(vital_card("📈", AMBER, "Peak CPRI", f"{risk_df['composite'].max():.2f}", "", "Highest in recording"))

    html(f'<div class="section-sub" style="margin-top:10px;">{IN_SAMPLE_NOTE}</div>')

    band_colors = {1: "rgba(45,212,191,0.10)", 2: "rgba(248,113,113,0.12)",
                   3: "rgba(251,191,36,0.10)", 4: "rgba(167,139,250,0.12)"}
    fig_risk = go.Figure()
    run_start = 0
    labels = risk_df["label"].tolist()
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[run_start]:
            lab = labels[run_start]
            if lab in band_colors:
                fig_risk.add_vrect(
                    x0=run_start - 0.5, x1=i - 0.5, fillcolor=band_colors[lab], line_width=0,
                    annotation_text=label_names.get(lab, ""), annotation_position="top left",
                    annotation_font=dict(size=11, color=MUTED),
                )
            run_start = i
    for col, name, color in [("physical", "Physiological arousal", TEAL),
                             ("emotional", "Stress", VIOLET),
                             ("composite", "CPRI", AMBER)]:
        fig_risk.add_trace(go.Scatter(
            x=risk_df["window"], y=risk_df[col], name=name,
            line=dict(color=color, width=3 if col == "composite" else 2),
            hovertemplate=name + ": %{y:.2f}<extra></extra>",
        ))
    fig_risk.add_hline(y=0.65, line_dash="dot", line_color=AMBER, line_width=1,
                       annotation_text="CPRI 0.65 (Level 3)", annotation_position="bottom right",
                       annotation_font=dict(size=10, color=AMBER))
    fig_risk.add_hline(y=0.80, line_dash="dot", line_color=RED, line_width=1,
                       annotation_text="CPRI 0.80 (Level 4)", annotation_position="top right",
                       annotation_font=dict(size=10, color=RED))
    fig_risk.add_vline(x=current_pos, line_width=2, line_dash="dash", line_color=TEXT)
    fig_risk.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=30, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Window index (60 s windows, 30 s step)", gridcolor="rgba(148,163,184,0.08)"),
        yaxis=dict(title="Score (0–1)", range=[0, 1.05], gridcolor="rgba(148,163,184,0.08)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(family="Manrope", color=MUTED),
        hovermode="x unified",
    )
    show_chart(fig_risk, key="risk_timeline")

with tab_trend:
    html('<div class="section-sub" style="margin-top:12px;">Heart rate and skin conductance across the recording. The dashed line is the window you are viewing.</div>')
    windows = filtered_data.reset_index(drop=True)

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=windows.index, y=windows["hr_mean"], name="Heart rate",
        line=dict(color=TEAL, width=2.5), yaxis="y",
        hovertemplate="Window %{x}<br>Heart rate: %{y:.1f}<extra></extra>",
    ))
    fig_trend.add_trace(go.Scatter(
        x=windows.index, y=windows["eda_mean"], name="Skin conductance",
        line=dict(color=VIOLET, width=2.5), yaxis="y2",
        hovertemplate="Window %{x}<br>EDA: %{y:.2f}<extra></extra>",
    ))
    fig_trend.add_vline(x=window_idx, line_width=2, line_dash="dash", line_color=AMBER)
    fig_trend.update_layout(
        height=340,
        margin=dict(l=20, r=20, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Window index (60 s windows, 30 s step)", gridcolor="rgba(148,163,184,0.08)"),
        yaxis=dict(title="Heart rate", gridcolor="rgba(148,163,184,0.08)", color=TEAL),
        yaxis2=dict(title="Skin conductance", overlaying="y", side="right", showgrid=False, color=VIOLET),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(family="Manrope", color=MUTED),
        hovermode="x unified",
    )
    show_chart(fig_trend, key="trend")

with tab_note:
    top_phys = local_shap["physio_explanations"][0] if local_shap["physio_explanations"] else None
    top_emo = local_shap["emotion_explanations"][0] if local_shap["emotion_explanations"] else None
    phys_line = f"{top_phys['feature']} (SHAP: {top_phys['shap_value']:+.3f})" if top_phys else "n/a"
    emo_line = f"{top_emo['feature']} (SHAP: {top_emo['shap_value']:+.3f})" if top_emo else "n/a"

    ehr_note = f"""[EMOVITAL CLINICAL ENCOUNTER SUMMARY]
Patient ID: {selected_subj}
Session Slice: Window #{window_idx} (Condition: {condition_name})
Composite Patient Risk Index (CPRI): {fusion_res.cpri_score:.2f} ({fusion_res.triage_level})
Alert Status: {fusion_res.alert_type}
Arousal Without Stress (shield): {'Yes' if fusion_res.suppressed_false_alarm else 'No'}

Vital Telemetry:
- Heart Rate (Mean/Std): 
{hr_val:{SIGN}.1f} bpm / {hr_std_val:.1f} bpm
- HRV RMSSD / SDNN: 
{rmssd_val:{SIGN}.1f} ms / {sdnn_val:.1f} ms
- EDA Mean / Dynamic Range: 
{eda_val:{SIGN}.2f} µS / {eda_range:.2f} µS
- Skin Temp Mean / Slope: 
{temp_val:{SIGN}.2f} °C / {temp_slope:+.3f} °C/min

Primary Contributing Drivers (FastAPI Tree-SHAP):
- Top Physiological Driver: 
{phys_line}
- Top Stress Driver: 
{emo_line}

Recommended Action:
{fusion_res.action_recommendation}

Note: prototype output, in-sample demonstration, not for clinical use.
"""
    st.text_area("Clinical note (ready to copy)", ehr_note, height=330)
    file_stem = f"EmoVital_Summary_Subj{selected_subj}_W{window_idx}"
    pdf_bytes = build_note_pdf({
        "patient": selected_subj,
        "window": f"#{window_idx}",
        "condition": condition_name,
        "triage": str(fusion_res.triage_level),
        "alert": str(fusion_res.alert_type).title(),
        "cpri": f"{fusion_res.cpri_score:.2f}",
        "suppressed": "Yes" if fusion_res.suppressed_false_alarm else "No",
        "hr": f"{hr_val:{SIGN}.1f} bpm / {hr_std_val:.1f} bpm",
        "hrv": f"{rmssd_val:{SIGN}.1f} ms / {sdnn_val:.1f} ms",
        "eda": f"{eda_val:{SIGN}.2f} \u00b5S / {eda_range:.2f} \u00b5S",
        "temp": f"{temp_val:{SIGN}.2f} \u00b0C / {temp_slope:+.3f} \u00b0C/min",
        "phys_driver": (NICE.get(top_phys["feature"], top_phys["feature"]) + f" (impact {top_phys['shap_value']:+.3f})") if top_phys else "n/a",
        "emo_driver": (NICE.get(top_emo["feature"], top_emo["feature"]) + f" (impact {top_emo['shap_value']:+.3f})") if top_emo else "n/a",
        "action": fusion_res.action_recommendation,
    })
    d1, d2, _ = st.columns([1, 1, 2])
    with d1:
        st.download_button("Download PDF", pdf_bytes, file_name=f"{file_stem}.pdf", mime="application/pdf")
    with d2:
        st.download_button("Download text (.txt)", ehr_note, file_name=f"{file_stem}.txt", mime="text/plain")