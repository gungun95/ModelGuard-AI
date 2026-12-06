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
        - This dashboard displays saved experiment snapshots; it is not a live monitoring service.
        - Drift detection uses statistical comparisons on offline datasets.
        - The controlled drift experiment deliberately changes selected feature distributions.
        - SHAP explainability uses exported plots and numerical values.
        - The health score and incident thresholds are prototype rules and require validation.
        - The saved model artifact is included, but this dashboard currently displays reports rather than accepting and scoring new user datasets.
        """
    )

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
