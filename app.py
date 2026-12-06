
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

st.markdown("""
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
""", unsafe_allow_html=True)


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


def show_unavailable(title, reason):
    st.title(title)
    st.warning(reason)


# --------------------------------------------------
# 3. LOAD EXISTING PROJECT ARTIFACTS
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


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🛡️ ModelGuard AI")
st.sidebar.caption("Model monitoring and reliability workspace")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Performance",
        "Data Quality",
        "Robustness",
        "Incidents",
        "Drift Monitor",
        "Explainability",
        "About & Data",
    ],
)

st.sidebar.divider()
st.sidebar.caption("B.Tech CSE AIML project prototype")
st.sidebar.caption("Reports shown are saved experiment snapshots.")


# --------------------------------------------------
# 5. OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("ModelGuard AI")
    st.subheader("Model monitoring overview")

    st.caption(
        "Snapshot based on uploaded experiment artifacts; "
        "not a live production monitoring service."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Model health score",
        f"{health_score:.1f}/100"
        if isinstance(health_score, (int, float))
        else "N/A",
    )

    c2.metric("Health status", str(health_status))

    c3.metric(
        "Incidents recorded",
        len(incidents) if incidents is not None else "N/A",
    )

    st.divider()
    st.markdown("### Baseline vs current performance")

    if baseline and current:

        metric_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
        ]

        perf_df = pd.DataFrame({
            "Metric": metric_names,
            "Baseline": [baseline.get(x) for x in metric_names],
            "Current": [current.get(x) for x in metric_names],
        }).set_index("Metric")

        st.bar_chart(perf_df)

        st.dataframe(
            perf_df.style.format("{:.4f}"),
            use_container_width=True,
        )

    else:
        st.warning("Performance JSON is unavailable.")

    left, right = st.columns(2)

    with left:

        st.markdown("### Incident summary")

        if (
            incidents is not None
            and not incidents.empty
            and "Severity" in incidents.columns
        ):

            summary = (
                incidents["Severity"]
                .value_counts()
                .rename_axis("Severity")
                .reset_index(name="Count")
            )

            st.dataframe(
                summary,
                hide_index=True,
                use_container_width=True,
            )

        else:
            st.info("No incident report data available.")

    with right:

        st.markdown("### Available experiment modules")

        modules = [
            ("Performance monitoring", baseline and current),
            ("Robustness experiments", robustness is not None),
            ("Missing-value experiments", missing is not None),
            ("Feature sensitivity", bidirectional is not None),
            ("Outlier analysis", outliers is not None),
            ("Drift detection", drift_comparison is not None),
            ("SHAP explainability", shap_importance is not None),
        ]

        for name, available in modules:
            st.write(("✅ " if available else "⚪ ") + name)


# --------------------------------------------------
# 6. PERFORMANCE MONITORING
# --------------------------------------------------

elif page == "Performance":

    st.title("Performance Monitoring")

    st.caption(
        "Stored baseline/current evaluation from the uploaded experiment."
    )

    if not baseline or not current:

        st.warning("Performance metrics are unavailable.")

    else:

        names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
        ]

        rows = []

        for name in names:

            b = baseline.get(name)
            c = current.get(name)

            rows.append({
                "Metric": name,
                "Baseline": b,
                "Current": c,
                "Change": c - b if b is not None and c is not None else None,
                "Degradation": max(0, b - c) if b is not None and c is not None else None,
            })

        df = pd.DataFrame(rows)

        columns = st.columns(4)

        for col, name in zip(columns, names):

            b = baseline.get(name)
            c = current.get(name)

            if b is not None and c is not None:

                col.metric(
                    name,
                    f"{c:.4f}",
                    f"{c - b:+.4f}",
                )

        st.markdown("### Baseline and current values")

        st.bar_chart(
            df.set_index("Metric")[["Baseline", "Current"]]
        )

        st.dataframe(
            df.style.format({
                "Baseline": "{:.4f}",
                "Current": "{:.4f}",
                "Change": "{:+.4f}",
                "Degradation": "{:.4f}",
            }),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Current values represent the saved controlled scenario, "
            "not continuously refreshed production metrics."
        )


# --------------------------------------------------
# 7. DATA QUALITY
# --------------------------------------------------

elif page == "Data Quality":

    st.title("Data Quality")

    st.caption("Outlier summary available in the exported artifacts.")

    if outliers is not None:

        st.markdown("### Outlier analysis")

        st.dataframe(
            outliers,
            hide_index=True,
            use_container_width=True,
        )

        if {
            "Feature",
            "Outlier Percentage",
        }.issubset(outliers.columns):

            chart_df = outliers.set_index("Feature")[
                ["Outlier Percentage"]
            ]

            st.bar_chart(chart_df)

    else:
        st.warning("Outlier report is missing.")

    st.info(
        "The uploaded artifacts do not contain the original dataset "
        "profiling report with missing-value and duplicate summaries. "
        "The controlled missingness experiment is shown under Robustness."
    )


# --------------------------------------------------
# 8. ROBUSTNESS TESTING
# --------------------------------------------------

elif page == "Robustness":

    st.title("Robustness Testing")

    st.caption("Controlled experiments from the uploaded CSV reports.")

    if robustness is not None:

        st.markdown("### Multi-level noise testing")

        st.dataframe(
            robustness,
            hide_index=True,
            use_container_width=True,
        )

        if {
            "Noise Level",
            "Accuracy",
            "F1 Score",
            "Prediction Agreement",
        }.issubset(robustness.columns):

            plot = robustness.set_index("Noise Level")[
                ["Accuracy", "F1 Score", "Prediction Agreement"]
            ]

            st.line_chart(plot)

    if missing is not None:

        st.markdown("### Controlled missingness validation")

        st.dataframe(
            missing,
            hide_index=True,
            use_container_width=True,
        )

        if {
            "Target Added Rate",
            "Accuracy",
            "F1 Score",
        }.issubset(missing.columns):

            plot = missing.set_index("Target Added Rate")[
                ["Accuracy", "F1 Score"]
            ]

            st.line_chart(plot)

    if bidirectional is not None:

        st.markdown("### Bidirectional feature sensitivity")

        st.dataframe(
            bidirectional,
            hide_index=True,
            use_container_width=True,
        )

    if perturbation is not None:

        st.markdown("### Single-direction feature perturbation")

        st.dataframe(
            perturbation,
            hide_index=True,
            use_container_width=True,
        )


# --------------------------------------------------
# 9. INCIDENT MANAGEMENT
# --------------------------------------------------

elif page == "Incidents":

    st.title("Incident Management")

    if incidents is not None and not incidents.empty:

        st.metric("Recorded incidents", len(incidents))

        st.dataframe(
            incidents,
            hide_index=True,
            use_container_width=True,
        )

        if "Severity" in incidents.columns:

            summary = (
                incidents["Severity"]
                .value_counts()
                .rename_axis("Severity")
                .reset_index(name="Count")
            )

            st.markdown("### Severity distribution")

            st.bar_chart(summary.set_index("Severity"))

        st.caption(
            "Recommendations are rule-based suggestions saved in the experiment report."
        )

    else:
        st.info("No incident report is available.")


# --------------------------------------------------
# 10. DRIFT MONITOR
# --------------------------------------------------

elif page == "Drift Monitor":

    st.title("Data Drift Monitor")

    st.caption(
        "Statistical comparison of reference data, normal test data, "
        "and a controlled drift experiment."
    )

    if (
        drift_normal is None
        or drift_controlled is None
        or drift_comparison is None
    ):

        st.error(
            "One or more Drift report files are missing. "
            "Check the data folder in GitHub."
        )

    else:

        # Summary metrics
        if drift_summary:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Features Tested",
                drift_summary.get("total_features_tested", "N/A"),
            )

            c2.metric(
                "Normal Drift",
                drift_summary.get("normal_drift_features", "N/A"),
            )

            c3.metric(
                "Controlled Drift",
                drift_summary.get("controlled_drift_features", "N/A"),
            )

            c4.metric(
                "New Drift Alerts",
                drift_summary.get("new_drift_alerts", "N/A"),
            )

            st.caption(
                f"Reference rows: {drift_summary.get('reference_rows', 'N/A')} "
                f"| Comparison rows: {drift_summary.get('comparison_rows', 'N/A')} "
                f"| Multiple testing correction: "
                f"{drift_summary.get('multiple_testing_correction', 'N/A')}"
            )

        st.divider()

        # New alerts
        st.subheader("New Drift Alerts")

        if "New_Drift_Alert" in drift_comparison.columns:

            alerts = drift_comparison[
                drift_comparison["New_Drift_Alert"].astype(bool)
            ].copy()

            if not alerts.empty:

                st.warning(
                    f"{len(alerts)} features showed newly detected drift "
                    "in the controlled experiment."
                )

                st.dataframe(
                    alerts,
                    hide_index=True,
                    use_container_width=True,
                )

            else:
                st.success("No new drift alerts in the comparison.")

        else:
            st.warning("New drift alert column is unavailable.")

        st.divider()

        # Normal reference comparison
        st.subheader("Normal Data Comparison")

        st.caption(
            "Reference X_train compared with the original X_test."
        )

        if "Drift Detected" in drift_normal.columns:

            normal_count = int(
                drift_normal["Drift Detected"].astype(bool).sum()
            )

            st.metric("Features with normal drift", normal_count)

        st.dataframe(
            drift_normal,
            hide_index=True,
            use_container_width=True,
        )

        st.divider()

        # Controlled comparison
        st.subheader("Controlled Drift Experiment")

        st.caption(
            "Reference X_train compared with the deliberately shifted X_drift."
        )

        if "Drift Detected" in drift_controlled.columns:

            controlled_count = int(
                drift_controlled["Drift Detected"].astype(bool).sum()
            )

            st.metric(
                "Features with controlled drift",
                controlled_count,
            )

        st.dataframe(
            drift_controlled,
            hide_index=True,
            use_container_width=True,
        )

        st.divider()

        # Feature-wise comparison
        st.subheader("Normal vs Controlled Drift")

        st.dataframe(
            drift_comparison,
            hide_index=True,
            use_container_width=True,
        )

        # Download reports
        st.divider()
        st.subheader("Download Drift Reports")

        download_columns = st.columns(3)

        download_files = [
            ("Normal Drift CSV", "drift_report.csv"),
            ("Controlled Drift CSV", "controlled_drift_report.csv"),
            ("Drift Comparison CSV", "drift_comparison.csv"),
        ]

        for col, (label, filename) in zip(
            download_columns,
            download_files,
        ):

            path = DATA_DIR / filename

            if path.exists():

                col.download_button(
                    label=label,
                    data=path.read_bytes(),
                    file_name=filename,
                    mime="text/csv",
                )

        summary_path = DATA_DIR / "drift_summary.json"

        if summary_path.exists():

            st.download_button(
                label="Download Drift Summary JSON",
                data=summary_path.read_bytes(),
                file_name="drift_summary.json",
                mime="application/json",
            )

        st.info(
            "These are offline statistical experiments using random "
            "train/test splits and a deliberately shifted test copy. "
            "They are not live production drift measurements."
        )


# --------------------------------------------------
# 11. SHAP EXPLAINABILITY
# --------------------------------------------------

elif page == "Explainability":

    st.title("Explainability (SHAP)")

    st.caption(
        "SHAP-based explanations generated from the trained Random Forest model."
    )

    summary_path = DATA_DIR / "shap_summary.png"
    waterfall_path = DATA_DIR / "shap_waterfall.png"
    values_path = DATA_DIR / "shap_values.csv"

    if shap_metadata:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Explained Samples",
            shap_metadata.get("explained_samples", "N/A"),
        )

        c2.metric(
            "Features Analyzed",
            shap_metadata.get("feature_count", "N/A"),
        )

        c3.metric(
            "Explained Class",
            shap_metadata.get("explained_class", "N/A"),
        )

        st.caption(
            f"Explainer: {shap_metadata.get('explainer', 'N/A')} "
            f"| Base value: {shap_metadata.get('base_value', 'N/A')}"
        )

    else:
        st.warning("SHAP metadata file is unavailable.")

    st.divider()

    st.subheader("Global Feature Impact")

    if summary_path.exists():

        st.image(
            str(summary_path),
            use_container_width=True,
        )

    else:
        st.warning("SHAP summary plot is missing.")

    if shap_importance is not None and not shap_importance.empty:

        st.subheader("Feature Importance Ranking")

        if {
            "Feature",
            "Mean_Absolute_SHAP",
        }.issubset(shap_importance.columns):

            top_features = shap_importance.head(15).copy()

            st.bar_chart(
                top_features.set_index("Feature")[
                    ["Mean_Absolute_SHAP"]
                ]
            )

            st.dataframe(
                shap_importance,
                hide_index=True,
                use_container_width=True,
            )

        else:
            st.warning(
                "The feature importance CSV does not contain "
                "the expected columns."
            )

    else:
        st.warning("SHAP feature importance data is unavailable.")

    st.divider()

    st.subheader("Individual Prediction Explanation")

    if waterfall_path.exists():

        st.image(
            str(waterfall_path),
            use_container_width=True,
        )

        st.caption(
            "Waterfall explanation for the first explained sample."
        )

    else:
        st.warning("SHAP waterfall plot is missing.")

    if values_path.exists():

        st.download_button(
            label="Download SHAP Values CSV",
            data=values_path.read_bytes(),
            file_name="shap_values.csv",
            mime="text/csv",
        )

    else:
        st.warning("SHAP values CSV is unavailable.")


# --------------------------------------------------
# 12. ABOUT AND DATA
# --------------------------------------------------

elif page == "About & Data":

    st.title("About ModelGuard AI")

    st.write(
        "ModelGuard AI is a B.Tech CSE AIML project prototype for evaluating "
        "data quality, model performance, drift, explainability, robustness, "
        "and incident signals."
    )

    st.markdown("### Artifact inventory")

    inventory = []

    if DATA_DIR.exists():

        for path in sorted(DATA_DIR.iterdir()):

            if path.is_file():

                inventory.append({
                    "File": path.name,
                    "Size (MB)": round(
                        path.stat().st_size / (1024 * 1024),
                        3,
                    ),
                })

    if inventory:

        st.dataframe(
            pd.DataFrame(inventory),
            hide_index=True,
            use_container_width=True,
        )

    else:
        st.warning("No data artifacts found.")

    st.markdown("### Important limitations")

    st.markdown("""
    - This dashboard displays saved experiment snapshots; it is not a live monitoring service.
    - Drift detection uses statistical comparisons on offline datasets.
    - The controlled drift experiment deliberately changes selected feature distributions.
    - SHAP explainability uses exported plots and numerical values.
    - The health score and incident thresholds are prototype rules and require validation.
    - The saved model artifact is included, but this dashboard currently displays reports rather than accepting and scoring new user datasets.
    """)

    st.markdown("### Run locally")

    st.code(
        "python -m pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="powershell",
    )


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("ModelGuard AI • Experimental dashboard")
