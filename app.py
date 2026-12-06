
from pathlib import Path
import json
import pandas as pd
import streamlit as st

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
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 14px;
        border-radius: 12px;
    }
    .small-note {font-size: 0.85rem; opacity: 0.78;}
</style>
""", unsafe_allow_html=True)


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

baseline = performance.get("baseline", {})
current = performance.get("current", {})
health_score = health.get("overall_health")
health_status = health.get("health_status", "Not available")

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
st.sidebar.caption("Reports shown are from the uploaded experiment export.")


def show_unavailable(title, reason):
    st.title(title)
    st.warning(reason)
    st.info(
        "This module's source data was not included in the uploaded ZIP. "
        "The dashboard intentionally does not invent or reconstruct missing results."
    )


if page == "Overview":

    st.title("ModelGuard AI")
    st.subheader("Model monitoring overview")
    st.caption(
        "Snapshot based on the uploaded experiment artifacts; "
        "not a live production monitor."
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
        int(len(incidents))
        if incidents is not None
        else "N/A",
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
            and "Severity" in incidents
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
        ]

        for name, available in modules:
            st.write(("✅ " if available else "⚪ ") + name)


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

            b, c = baseline.get(name), current.get(name)

            rows.append({
                "Metric": name,
                "Baseline": b,
                "Current": c,
                "Change": (
                    c - b
                    if b is not None and c is not None
                    else None
                ),
                "Degradation": (
                    max(0, b - c)
                    if b is not None and c is not None
                    else None
                ),
            })

        df = pd.DataFrame(rows)

        a, b, c, d = st.columns(4)

        for col, name in zip([a, b, c, d], names):

            delta = current[name] - baseline[name]

            col.metric(
                name,
                f"{current[name]:.4f}",
                f"{delta:+.4f}",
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
            "The current values represent the saved controlled scenario, "
            "not continuously refreshed production metrics."
        )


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

        if {"Feature", "Outlier Percentage"}.issubset(outliers.columns):

            chart_df = outliers.set_index("Feature")[
                ["Outlier Percentage"]
            ]

            st.bar_chart(chart_df)

    else:
        st.warning("Outlier report is missing.")

    st.info(
        "The ZIP does not contain the original dataset profiling report "
        "with missing-value and duplicate summaries. "
        "The controlled missingness experiment is shown under Robustness."
    )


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

        if "Noise Level" in robustness.columns:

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

        if "Target Added Rate" in missing.columns:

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


elif page == "Drift Monitor":

    show_unavailable(
        "Drift Monitor",
        "Drift-analysis results were discussed in the notebook, "
        "but no drift report CSV or drift metrics JSON was included "
        "in this project export.",
    )


elif page == "Explainability":

    st.title("Explainability (SHAP)")

    st.caption(
        "SHAP-based explanations generated from the trained Random Forest model."
    )

    shap_metadata = load_json("shap_metadata.json")
    shap_importance = load_csv("shap_feature_importance.csv")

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


elif page == "About & Data":

    st.title("About ModelGuard AI")

    st.write(
        "ModelGuard AI is a B.Tech CSE AIML project prototype for evaluating "
        "data quality, model performance, drift, explainability, robustness, "
        "and incident signals."
    )

    st.markdown("### Artifact inventory")

    inventory = []

    for path in sorted(DATA_DIR.iterdir()):

        if path.is_file():

            inventory.append({
                "File": path.name,
                "Size (MB)": round(
                    path.stat().st_size / (1024 * 1024),
                    3,
                ),
            })

    st.dataframe(
        pd.DataFrame(inventory),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("### Important limitations")

    st.markdown("""
    - This dashboard displays saved experiment snapshots; it is not a live monitoring service.
    - Drift analysis is not yet integrated because its report export is unavailable.
    - SHAP explainability outputs are now integrated using exported plots and numerical values.
    - The health score and incident thresholds are prototype rules and require validation.
    - The saved model artifact is included, but this dashboard currently displays reports rather than accepting and scoring new user datasets.
    """)

    st.markdown("### Run locally")

    st.code(
        "python -m pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="powershell",
    )


st.sidebar.divider()
st.sidebar.caption("ModelGuard AI • Experimental dashboard")
