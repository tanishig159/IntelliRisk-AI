"""Page 3: Credit Card Fraud Detection & Batch Transaction Monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    ACCENT_BLUE,
    RISK_HIGH_COLOR,
    RISK_LOW_COLOR,
    RISK_MED_COLOR,
    TEXT_PRIMARY,
    get_untouched_test_splits,
    load_selected_artifact,
    load_shap_bundle_cached,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)
from src.config import FRAUD_TARGET
from src.explainability.shap_explainer import explain_single_prediction


def validate_and_prepare_fraud_csv(
    df: pd.DataFrame, required_features: list[str]
) -> tuple[pd.DataFrame | None, list[str], bool]:
    """
    Validate an uploaded transaction CSV against the fraud model input schema.

    - Requires all 30 model features (`Time`, `V1`..`V28`, `Amount`).
    - Does NOT require `Class`; if `Class` is present, drops it so it is never
      used as an input feature.
    - Rejects missing columns, empty DataFrames, missing values, or non-numeric types.
    """
    if df.empty:
        return None, ["Uploaded CSV contains 0 rows."], False

    has_class_col = FRAUD_TARGET in df.columns
    working = df.drop(columns=[FRAUD_TARGET]).copy() if has_class_col else df.copy()

    missing_cols = [c for c in required_features if c not in working.columns]
    if missing_cols:
        return (
            None,
            [f"Missing required model columns: {', '.join(missing_cols)}"],
            has_class_col,
        )

    X_input = working[required_features].copy()
    non_numeric = [
        c for c in required_features if not pd.api.types.is_numeric_dtype(X_input[c])
    ]
    if non_numeric:
        return (
            None,
            [f"Non-numeric values found in columns: {', '.join(non_numeric)}"],
            has_class_col,
        )

    if X_input.isnull().any().any():
        null_cols = X_input.columns[X_input.isnull().any()].tolist()
        return (
            None,
            [f"Missing (NaN) values found in required columns: {', '.join(null_cols)}"],
            has_class_col,
        )

    if np.isinf(X_input.to_numpy(dtype=float)).any():
        return None, ["Infinite values (+/-inf) detected in uploaded CSV."], has_class_col

    return X_input, [], has_class_col


def _render_batch_results(
    X_input: pd.DataFrame,
    pipeline: object,
    threshold: float,
    source_label: str,
    class_ignored: bool,
) -> None:
    """Score transactions and render metrics, charts, top alerts, and CSV download."""
    probs = pipeline.predict_proba(X_input)[:, 1]
    preds = (probs >= threshold).astype(int)

    fraud_count = int(np.sum(preds == 1))
    genuine_count = int(np.sum(preds == 0))
    total = len(probs)
    fraud_rate = (fraud_count / total * 100.0) if total > 0 else 0.0

    if class_ignored:
        st.info(
            "Target column `Class` was detected in the uploaded CSV and explicitly "
            "excluded before model inference."
        )

    st.caption(f"Screening source: {source_label}")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Transactions Screened", f"{total:,}", "Validated input rows", ACCENT_BLUE)
    with k2:
        render_kpi_card("Detected Fraud", f"{fraud_count:,}", f"Rate: {fraud_rate:.3f}%", RISK_HIGH_COLOR)
    with k3:
        render_kpi_card("Genuine Transactions", f"{genuine_count:,}", "Below alert cutoff", RISK_LOW_COLOR)
    with k4:
        render_kpi_card("Classification Threshold", f"{threshold:.4f}", "OOF-tuned LightGBM cutoff", ACCENT_BLUE)

    scored_df = X_input.copy()
    scored_df.insert(0, "Fraud_Probability", probs)
    scored_df.insert(1, "Predicted_Class", preds)
    scored_df.insert(
        2,
        "Risk_Status",
        np.where(preds == 1, "Suspicious (Fraud Alert)", "Genuine"),
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_hist = px.histogram(
            scored_df,
            x="Fraud_Probability",
            color="Risk_Status",
            nbins=40,
            log_y=True,
            color_discrete_map={
                "Genuine": RISK_LOW_COLOR,
                "Suspicious (Fraud Alert)": RISK_HIGH_COLOR,
            },
            title="Transaction Fraud Probability Distribution (Log Scale)",
        )
        fig_hist.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=RISK_MED_COLOR,
            annotation_text=f"Threshold ({threshold:.4f})",
            annotation_font_color=TEXT_PRIMARY,
        )
        st.plotly_chart(style_plotly_fig(fig_hist, height=380), use_container_width=True)

    with ch2:
        summary_bar = pd.DataFrame(
            {
                "Classification": ["Genuine (0)", "Suspicious Fraud (1)"],
                "Count": [genuine_count, fraud_count],
            }
        )
        fig_bar = px.bar(
            summary_bar,
            x="Classification",
            y="Count",
            color="Classification",
            text="Count",
            log_y=True,
            color_discrete_map={
                "Genuine (0)": RISK_LOW_COLOR,
                "Suspicious Fraud (1)": RISK_HIGH_COLOR,
            },
            title="Genuine vs. Detected Fraudulent Count (Log Scale)",
        )
        fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside", textfont=dict(color=TEXT_PRIMARY))
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_bar, height=380), use_container_width=True)

    st.subheader("Highest-Risk Transactions (Top 25 by Predicted Probability)")
    top_risk = scored_df.sort_values("Fraud_Probability", ascending=False).head(25)
    display_cols = ["Fraud_Probability", "Predicted_Class", "Risk_Status", "Time", "Amount", "V14", "V17", "V12", "V10"]
    available_display = [c for c in display_cols if c in top_risk.columns]
    st.dataframe(
        top_risk[available_display].style.format({"Fraud_Probability": "{:.6f}", "Amount": "{:,.2f}"}),
        use_container_width=True,
    )

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Fraud Predictions CSV",
        data=csv_bytes,
        file_name="intellirisk_fraud_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_fraud_detection_page() -> None:
    """Render the Credit Card Fraud Detection transaction monitoring page."""
    render_page_header(
        title="Credit Card Fraud Detection & Transaction Monitoring",
        subtitle=(
            "Batch-screen transactions via CSV upload using the serialized "
            "class-weighted LightGBM fraud pipeline (Time, V1–V28, Amount)."
        ),
        badge="Pipeline B • Kaggle Fraud Detection Model",
    )

    artifact = load_selected_artifact("fraud_detection")
    pipeline = artifact["pipeline"]
    metadata = artifact["metadata"]
    threshold = float(metadata["threshold"])
    required_features = list(metadata["feature_names_raw"])

    st.markdown(
        '<div class="ir-note-box">'
        '<b>Schema Note:</b> Features <span class="ir-inline-code">V1</span>–'
        '<span class="ir-inline-code">V28</span> are anonymized '
        "PCA principal components from the ULB/Kaggle credit card dataset and do not "
        "represent named attributes such as merchant, card type, or geography. "
        'Uploaded CSVs do not require <span class="ir-inline-code">Class</span>; '
        "if present, it is automatically ignored."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.spinner("Loading Fraud Detection pipeline and test-split transactions..."):
        snapshot = get_untouched_test_splits()
        X_f_test = snapshot["fraud_X_test"]
        y_f_test = snapshot["fraud_y_test"]

    # Provide downloadable real sample CSV (without Class) so users can test CSV upload directly
    fraud_rows = X_f_test[y_f_test == 1].head(25)
    genuine_rows = X_f_test[y_f_test == 0].head(175)
    sample_export_df = pd.concat([fraud_rows, genuine_rows], axis=0).sample(
        frac=1.0, random_state=42
    )
    sample_csv_bytes = sample_export_df.to_csv(index=False).encode("utf-8")

    c_up, c_dl = st.columns([3, 1])
    with c_up:
        uploaded_file = st.file_uploader(
            "Upload Transaction Batch CSV (`Time`, `V1`..`V28`, `Amount`; optional `Class` ignored)",
            type=["csv"],
        )
    with c_dl:
        st.markdown("<br/>", unsafe_allow_html=True)
        st.download_button(
            "Download Real Sample CSV (200 Test Tx)",
            data=sample_csv_bytes,
            file_name="sample_transactions_no_class.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV file: {exc}")
            return

        X_valid, errors, class_ignored = validate_and_prepare_fraud_csv(
            uploaded_df, required_features
        )
        if errors:
            for err in errors:
                st.error(err)
            return

        _render_batch_results(
            X_input=X_valid,
            pipeline=pipeline,
            threshold=threshold,
            source_label=f"Uploaded CSV (`{uploaded_file.name}`)",
            class_ignored=class_ignored,
        )
    else:
        st.markdown("#### Untouched Test-Split Screening Preview (1,000 Stratified Transactions)")
        if "run_fraud_demo_batch" not in st.session_state:
            st.session_state["run_fraud_demo_batch"] = True
        if st.button("Screen 1,000 Untouched Test Transactions Now", type="primary"):
            st.session_state["run_fraud_demo_batch"] = True

        if st.session_state.get("run_fraud_demo_batch"):
            demo_fraud = X_f_test[y_f_test == 1]  # all 98 test frauds
            demo_gen = X_f_test[y_f_test == 0].sample(n=902, random_state=42)
            demo_batch = pd.concat([demo_fraud, demo_gen], axis=0).sample(
                frac=1.0, random_state=42
            )
            _render_batch_results(
                X_input=demo_batch,
                pipeline=pipeline,
                threshold=threshold,
                source_label="Built-in Untouched Test Split Sample (98 actual frauds + 902 genuine)",
                class_ignored=False,
            )

    # Optional Individual Transaction Inspector with SHAP
    with st.expander("Optional: Inspect & Score an Individual Transaction (with Local SHAP)"):
        st.caption(
            "Because `V1`–`V28` are anonymized PCA projections rather than raw business fields, "
            "you can select an actual transaction from the untouched test split and optionally adjust "
            "`Time`, `Amount`, or key separating PCA components (`V14`, `V17`, `V12`, `V10`) to see how the score reacts."
        )
        idx_choice = st.number_input(
            f"Select untouched fraud test row index (0 to {len(X_f_test) - 1:,})",
            min_value=0,
            max_value=len(X_f_test) - 1,
            value=0,
            step=1,
            key="fraud_single_idx",
        )
        base_row = X_f_test.iloc[int(idx_choice)].copy()
        actual_lbl = int(y_f_test[int(idx_choice)])
        st.caption(f"Actual test-set label for row #{int(idx_choice)}: `Class = {actual_lbl}`")

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            base_row["Time"] = st.number_input("Time (seconds)", min_value=0.0, value=float(base_row["Time"]), step=60.0)
        with e2:
            base_row["Amount"] = st.number_input("Amount", min_value=0.0, value=float(base_row["Amount"]), step=5.0)
        with e3:
            base_row["V14"] = st.number_input("V14 (PCA component)", value=float(base_row["V14"]), step=0.25)
        with e4:
            base_row["V17"] = st.number_input("V17 (PCA component)", value=float(base_row["V17"]), step=0.25)

        if st.button("Score & Explain Individual Transaction"):
            tx_df = pd.DataFrame([base_row.to_dict()])[required_features]
            bundle = load_shap_bundle_cached("fraud_detection")
            exp = explain_single_prediction(bundle, tx_df, top_n=10)
            prob = exp["probability"]
            flagged = prob >= threshold
            st.markdown(
                f"**Predicted Fraud Probability:** `{prob:.4%}` | "
                f"**Decision (thr={threshold:.4f}):** "
                f"{'🚨 Suspicious Fraud Alert' if flagged else '✅ Genuine'}"
            )
            st.write(exp["summary_text"])
            top_df = exp["top_contributions_df"].iloc[::-1]
            fig_s = go.Figure(
                go.Bar(
                    x=top_df["SHAP Contribution"],
                    y=top_df["Feature"],
                    orientation="h",
                    marker_color=[
                        RISK_HIGH_COLOR if v >= 0 else RISK_LOW_COLOR
                        for v in top_df["SHAP Contribution"]
                    ],
                    text=[f"{v:+.3f}" for v in top_df["SHAP Contribution"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_PRIMARY),
                )
            )
            fig_s.update_layout(
                title="Local SHAP Feature Contributions (Log-Odds)",
                xaxis_title="SHAP Contribution",
                yaxis_title="Feature",
            )
            st.plotly_chart(style_plotly_fig(fig_s, height=380), use_container_width=True)
