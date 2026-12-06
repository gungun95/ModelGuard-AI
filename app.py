from pathlib import Path
import json
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="ModelGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 2. DATA LOADING FUNCTIONS
# --------------------------------------------------

def load_csv(name):
    path = DATA_DIR / name
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {name}: {exc}")
        return None


def load_json(name):
    path = DATA_DIR / name
    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Could not read {name}: {exc}")
        return None


# --------------------------------------------------
# 3. LOAD PROJECT ARTIFACTS
# --------------------------------------------------

performance = load_json("performance.json") or {}
health = load_json("health_summary.json") or {}

results = load_csv("results_df.csv")
outliers = load_csv("outlier_df.csv")
robustness = load_csv("robustness_df.csv")
missing = load_csv("validation_df.csv")
perturbation = load_csv("perturbation_df.csv")
bidirectional = load_csv("bidirectional_report.csv")
incidents = load_csv("incident_report_df.csv")
incident_status = load_csv("incident_df.csv")

# SHAP artifacts
shap_metadata = load_json("shap_metadata.json")
shap_importance = load_csv("shap_feature_importance.csv")

# Drift artifacts
drift_summary = load_json("drift_summary.json")
drift_normal = load_csv("drift_report.csv")
drift_controlled = load_csv("controlled_drift_report.csv")
drift_comparison = load_csv("drift_comparison.csv")

baseline = performance.get("baseline", {})
current = performance.get("current", {})
health_score = health.get("overall_health")
health_status = health.get("health_status", "Not available")
