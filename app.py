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
# DYNAMIC DRIFT ANALYSIS HELPERS
# --------------------------------------------------

def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values in original order."""
    import numpy as np

    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid_indices = np.where(np.isfinite(values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = values[valid_indices]
    order = np.argsort(valid_p)
    ranked = valid_p[order]
    m = len(ranked)
    ranked_adjusted = ranked * m / np.arange(1, m + 1)
    ranked_adjusted = np.minimum.accumulate(ranked_adjusted[::-1])[::-1]
    ranked_adjusted = np.clip(ranked_adjusted, 0.0, 1.0)

    restored = np.empty(m, dtype=float)
    restored[order] = ranked_adjusted
    adjusted[valid_indices] = restored
    return adjusted


def calculate_uploaded_drift(reference_df, current_df, alpha=0.05, excluded_column=None):
    """Compare matching columns using KS (numeric) or Chi-square (categorical)."""
    import numpy as np
    from scipy.stats import chi2_contingency, ks_2samp

    common_columns = [
        column for column in reference_df.columns
        if column in current_df.columns and column != excluded_column
    ]

    rows = []
    for column in common_columns:
        ref_series = reference_df[column]
        cur_series = current_df[column]
        ref_missing = float(ref_series.isna().mean() * 100)
        cur_missing = float(cur_series.isna().mean() * 100)

        is_numeric = (
            pd.api.types.is_numeric_dtype(ref_series)
            and pd.api.types.is_numeric_dtype(cur_series)
        )

        if is_numeric:
            ref_values = pd.to_numeric(ref_series, errors="coerce").dropna()
            cur_values = pd.to_numeric(cur_series, errors="coerce").dropna()

            if len(ref_values) < 2 or len(cur_values) < 2:
                statistic, p_value = np.nan, np.nan
                test_name = "KS test (insufficient non-null values)"
            else:
                test_result = ks_2samp(ref_values, cur_values, alternative="two-sided", method="auto")
                statistic = float(test_result.statistic)
                p_value = float(test_result.pvalue)
                test_name = "Kolmogorov-Smirnov"

            rows.append({
                "Feature": column,
                "Feature Type": "Numeric",
                "Test": test_name,
                "Reference Rows": int(len(ref_values)),
                "Current Rows": int(len(cur_values)),
                "Test Statistic": statistic,
                "P-Value": p_value,
                "Reference Missing %": ref_missing,
                "Current Missing %": cur_missing,
            })
        else:
            # Treat missing values as an explicit category for categorical drift.
            missing_label = "__MODEL_GUARD_MISSING__"
            ref_values = ref_series.astype("string").fillna(missing_label)
            cur_values = cur_series.astype("string").fillna(missing_label)
            categories = sorted(set(ref_values.unique()) | set(cur_values.unique()))
            ref_counts = ref_values.value_counts().reindex(categories, fill_value=0)
            cur_counts = cur_values.value_counts().reindex(categories, fill_value=0)
            contingency = np.vstack([ref_counts.to_numpy(), cur_counts.to_numpy()])

            if contingency.shape[1] < 2:
                statistic, p_value = 0.0, 1.0
                test_name = "Chi-square (one category)"
            else:
                try:
                    test_result = chi2_contingency(contingency, correction=False)
                    statistic = float(test_result.statistic)
                    p_value = float(test_result.pvalue)
                    test_name = "Chi-square"
                except ValueError:
                    statistic, p_value = np.nan, np.nan
                    test_name = "Chi-square (not computable)"

            rows.append({
                "Feature": column,
                "Feature Type": "Categorical",
                "Test": test_name,
                "Reference Rows": int(len(ref_series)),
                "Current Rows": int(len(cur_series)),
                "Test Statistic": statistic,
                "P-Value": p_value,
                "Reference Missing %": ref_missing,
                "Current Missing %": cur_missing,
            })

    report = pd.DataFrame(rows)
    if report.empty:
        return report

    report["Adjusted P-Value"] = benjamini_hochberg(report["P-Value"].tolist())
    report["Drift Detected"] = report["Adjusted P-Value"] < alpha
    report["Missing Rate Change (pp)"] = (
        report["Current Missing %"] - report["Reference Missing %"]
    )
    report = report.sort_values(
        by="Adjusted P-Value", ascending=True, na_position="last"
    ).reset_index(drop=True)
    return report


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
        "Uploaded Data Drift",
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
        metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]

        perf_df = pd.DataFrame(
            {
                "Baseline": [baseline.get(x) for x in metric_names],
                "Current": [current.get(x) for x in metric_names],
            },
            index=metric_names,
        )

        # Round chart-only values so hover tooltips stay readable.
        # The underlying performance values and displayed table remain unchanged.
        st.line_chart(perf_df.round(4), height=350)
        st.caption("Baseline and current evaluation metrics (values shown to 4 decimal places).")

        st.dataframe(
            perf_df.rename_axis("Metric").style.format("{:.4f}"),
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
            ("Performance monitoring", bool(baseline and current)),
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
        metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
        rows = []

        for name in metric_names:
            b = baseline.get(name)
            c = current.get(name)

            rows.append(
                {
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
                }
            )

        df = pd.DataFrame(rows)

        columns = st.columns(4)
        for col, name in zip(columns, metric_names):
            b = baseline.get(name)
            c = current.get(name)

            if b is not None and c is not None:
                col.metric(name, f"{c:.4f}", f"{c - b:+.4f}")

        st.markdown("### Baseline and current values")

        # Two separate lines; round chart-only values for readable tooltips.
        # The full-precision values are retained in the calculations and table.
        chart_df = df.set_index("Metric")[["Baseline", "Current"]]
        st.line_chart(chart_df.round(4), height=350)
        st.caption("Baseline vs current metrics (chart values rounded to 4 decimal places).")

        st.dataframe(
            df.style.format(
                {
                    "Baseline": "{:.4f}",
                    "Current": "{:.4f}",
                    "Change": "{:+.4f}",
                    "Degradation": "{:.4f}",
                }
            ),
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

        if {"Feature", "Outlier Percentage"}.issubset(outliers.columns):
            chart_df = outliers.set_index("Feature")[["Outlier Percentage"]]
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
        st.subheader("Normal vs Controlled Drift")
        st.dataframe(
            drift_comparison,
            hide_index=True,
            use_container_width=True,
        )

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
# 11. UPLOADED DATA DRIFT ANALYSIS
# --------------------------------------------------

elif page == "Uploaded Data Drift":

    st.title("Uploaded Data Drift Analysis")
    st.caption(
        "Upload a reference dataset and a newer dataset to calculate drift "
        "from the files you provide."
    )

    st.info(
        "Upload two CSV files with matching feature columns. The reference file "
        "should represent the training/baseline data; the current file should "
        "represent newer incoming data. This runs an on-demand analysis, not "
        "continuous production monitoring."
    )

    upload_left, upload_right = st.columns(2)
    with upload_left:
        reference_file = st.file_uploader(
            "1. Upload reference CSV", type=["csv"], key="reference_drift_csv"
        )
    with upload_right:
        current_file = st.file_uploader(
            "2. Upload current/new CSV", type=["csv"], key="current_drift_csv"
        )

    alpha = st.select_slider(
        "Drift significance threshold (adjusted p-value)",
        options=[0.01, 0.05, 0.10],
        value=0.05,
        format_func=lambda value: f"{value:.2f}",
    )

    if reference_file is not None and current_file is not None:
        try:
            reference_df = pd.read_csv(reference_file)
            current_df = pd.read_csv(current_file)

            if reference_df.empty or current_df.empty:
                st.error("One or both uploaded CSV files contain no data rows.")
            elif reference_df.columns.duplicated().any() or current_df.columns.duplicated().any():
                st.error("Duplicate column names were found. Rename duplicate columns and upload again.")
            else:
                common_columns = [
                    column for column in reference_df.columns
                    if column in current_df.columns
                ]
                reference_only = [
                    column for column in reference_df.columns
                    if column not in current_df.columns
                ]
                current_only = [
                    column for column in current_df.columns
                    if column not in reference_df.columns
                ]

                st.markdown("### Upload summary")
                m1, m2, m3 = st.columns(3)
                m1.metric("Reference rows", f"{len(reference_df):,}")
                m2.metric("Current rows", f"{len(current_df):,}")
                m3.metric("Matching columns", len(common_columns))

                if reference_only or current_only:
                    with st.expander("View columns that do not match"):
                        st.write("Only in reference:", reference_only or "None")
                        st.write("Only in current:", current_only or "None")

                if not common_columns:
                    st.error("No matching column names were found. The files cannot be compared.")
                else:
                    excluded_column = st.selectbox(
                        "Optional: exclude a target/label column from drift analysis",
                        options=["(Do not exclude)"] + common_columns,
                        help="Exclude the prediction target if you only want to monitor input features.",
                    )
                    if excluded_column == "(Do not exclude)":
                        excluded_column = None

                    if st.button("Run drift analysis", type="primary", use_container_width=True):
                        with st.spinner("Comparing uploaded datasets..."):
                            try:
                                drift_result = calculate_uploaded_drift(
                                    reference_df,
                                    current_df,
                                    alpha=alpha,
                                    excluded_column=excluded_column,
                                )
                                st.session_state["uploaded_drift_result"] = drift_result
                                st.session_state["uploaded_drift_alpha"] = alpha
                                st.session_state["uploaded_drift_ref_name"] = reference_file.name
                                st.session_state["uploaded_drift_cur_name"] = current_file.name
                            except Exception as exc:
                                st.error(f"Drift analysis failed: {exc}")

                    drift_result = st.session_state.get("uploaded_drift_result")
                    if drift_result is not None:
                        result_alpha = st.session_state.get("uploaded_drift_alpha", alpha)
                        alert_count = int(drift_result["Drift Detected"].fillna(False).sum())
                        total_count = len(drift_result)
                        r1, r2, r3 = st.columns(3)
                        r1.metric("Features analysed", total_count)
                        r2.metric("Drift alerts", alert_count)
                        r3.metric("Significance threshold", f"{result_alpha:.2f}")

                        st.markdown("### Drift results")
                        if alert_count:
                            st.warning(
                                f"Drift detected in {alert_count} of {total_count} analysed features."
                            )
                        else:
                            st.success("No statistically significant feature drift detected at the selected threshold.")

                        display_result = drift_result.copy()
                        numeric_cols = [
                            "Test Statistic", "P-Value", "Adjusted P-Value",
                            "Reference Missing %", "Current Missing %",
                            "Missing Rate Change (pp)",
                        ]
                        display_result[numeric_cols] = display_result[numeric_cols].round(6)
                        st.dataframe(display_result, hide_index=True, use_container_width=True)

                        if alert_count:
                            st.markdown("### Drift alert features")
                            st.dataframe(
                                display_result[display_result["Drift Detected"]],
                                hide_index=True,
                                use_container_width=True,
                            )

                        st.download_button(
                            "Download uploaded-data drift report",
                            data=drift_result.to_csv(index=False).encode("utf-8"),
                            file_name="uploaded_data_drift_report.csv",
                            mime="text/csv",
                        )
                        st.caption(
                            f"Compared {st.session_state.get('uploaded_drift_ref_name', 'reference CSV')} "
                            f"against {st.session_state.get('uploaded_drift_cur_name', 'current CSV')}. "
                            "P-values are adjusted across the analysed features using Benjamini–Hochberg."
                        )
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV file(s): {exc}")
    else:
        st.warning("Upload both CSV files to begin the analysis.")

    st.markdown("### How the tests work")
    st.markdown(
        "- **Numeric features:** two-sample Kolmogorov–Smirnov test compares distributions.\n"
        "- **Categorical features:** Chi-square test compares category frequencies.\n"
        "- **Multiple testing:** Benjamini–Hochberg adjusts p-values across tested features.\n"
        "- **Alert rule:** adjusted p-value below the selected threshold is flagged as drift."
    )
    st.caption(
        "A drift alert indicates a statistical distribution change; it does not by itself prove "
        "that model accuracy has fallen or that the model must be retrained."
    )


# --------------------------------------------------
# 12. SHAP EXPLAINABILITY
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
        st.image(str(summary_path), use_container_width=True)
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
                top_features.set_index("Feature")[["Mean_Absolute_SHAP"]]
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
        st.image(str(waterfall_path), use_container_width=True)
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
# 13. ABOUT AND DATA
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
                inventory.append(
                    {
                        "File": path.name,
                        "Size (MB)": round(
                            path.stat().st_size / (1024 * 1024),
                            3,
                        ),
                    }
                )

    if inventory:
        st.dataframe(
            pd.DataFrame(inventory),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.warning("No data artifacts found.")

    st.markdown("### Important limitations")
    st.markdown(
        """
        - Existing dashboard pages display saved experiment snapshots.
        - Uploaded Data Drift performs on-demand statistical comparisons between two CSV files; it is not continuous live monitoring.
        - Drift detection uses statistical tests and multiple-testing correction; a drift alert does not automatically mean model performance has degraded.
        - The controlled drift experiment deliberately changes selected feature distributions.
        - SHAP explainability uses exported plots and numerical values.
        - The health score and incident thresholds are prototype rules and require validation.
        - The saved model artifact is included, but this dashboard does not yet score uploaded records or continuously monitor a deployed model.
        """
    )

    st.markdown("### Run locally")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="powershell",
    )


# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("ModelGuard AI • Experimental dashboard")
