"""Page 1: Executive Overview for IntelliRisk AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    ACCENT_BLUE,
    PRIMARY_BLUE,
    RISK_HIGH_COLOR,
    RISK_LOW_COLOR,
    RISK_MED_COLOR,
    TEAL_ACCENT,
    TEXT_PRIMARY,
    classify_credit_risk,
    get_untouched_test_splits,
    load_results_csv,
    load_selected_artifact,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def render_overview_page() -> None:
    """Render the Executive Overview page with real dataset and test-split stats."""
    render_page_header(
        title="Executive Risk & Fraud Intelligence Overview",
        subtitle=(
            "Unified portfolio view combining Credit Default Risk (UCI Dataset) "
            "and Credit Card Fraud Detection (Kaggle Dataset) using locally "
            "serialized LightGBM pipelines."
        ),
        badge="IntelliRisk AI • Local Inference Platform",
    )

    with st.spinner("Loading datasets, saved LightGBM models, and untouched test-split snapshot..."):
        snapshot = get_untouched_test_splits()
        credit_art = load_selected_artifact("credit_default")
        fraud_art = load_selected_artifact("fraud_detection")
        credit_comp = load_results_csv("credit_default_model_comparison.csv")
        fraud_comp = load_results_csv("fraud_detection_model_comparison.csv")

    c_meta = credit_art["metadata"]["evaluation_summary"]
    f_meta = fraud_art["metadata"]["evaluation_summary"]

    c_probs = snapshot["credit_test_probs"]
    c_thr = snapshot["credit_threshold"]
    c_tiers = np.array([classify_credit_risk(float(p), c_thr) for p in c_probs])
    c_flagged = int(np.sum(c_probs >= c_thr))
    c_high_tier = int(np.sum(c_tiers == "High"))

    f_probs = snapshot["fraud_test_probs"]
    f_thr = snapshot["fraud_threshold"]
    f_flagged = int(np.sum(f_probs >= f_thr))
    f_actual_test_frauds = int(np.sum(snapshot["fraud_y_test"] == 1))

    st.markdown(
        '<div class="ir-note-box">'
        "<b>Data Provenance Notice:</b> Dataset totals reflect the complete raw "
        "datasets (<b>30,000</b> credit accounts; <b>284,807</b> transactions). "
        "Predicted risk alerts and suspicious transaction counts are computed live "
        "by the serialized LightGBM models on the <b>untouched 20% held-out test splits</b> "
        "(<b>6,000</b> credit accounts; <b>56,962</b> transactions)."
        "</div>",
        unsafe_allow_html=True,
    )

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Credit Accounts",
            f"{snapshot['credit_total_rows']:,}",
            f"Historical defaults: {snapshot['credit_actual_defaults']:,} (22.12%)",
            ACCENT_BLUE,
        )
    with k2:
        render_kpi_card(
            "Flagged Credit Risk (Test Split)",
            f"{c_flagged:,} / {len(c_probs):,}",
            f"High-risk tier (>=50%): {c_high_tier:,} | thr={c_thr:.3f}",
            RISK_MED_COLOR,
        )
    with k3:
        render_kpi_card(
            "Total Card Transactions",
            f"{snapshot['fraud_total_rows']:,}",
            f"Confirmed frauds: {snapshot['fraud_actual_frauds']:,} (0.173%)",
            PRIMARY_BLUE,
        )
    with k4:
        render_kpi_card(
            "Detected Suspicious Tx (Test Split)",
            f"{f_flagged:,} / {len(f_probs):,}",
            f"Actual test frauds: {f_actual_test_frauds} | thr={f_thr:.3f}",
            RISK_HIGH_COLOR,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Second KPI Row: Selected Model Test Performance
    m1, m2 = st.columns(2)
    with m1:
        st.subheader("Credit Default Model — LightGBM (Test Set)")
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("ROC-AUC", f"{c_meta['ROC-AUC']:.4f}", "Primary ranking metric", ACCENT_BLUE)
        with c2:
            render_kpi_card("PR-AUC", f"{c_meta['PR-AUC']:.4f}", f"F1: {c_meta['F1 (%)']:.2f}%", RISK_LOW_COLOR)
        with c3:
            render_kpi_card("Default Recall", f"{c_meta['Recall (%)']:.2f}%", f"Precision: {c_meta['Precision (%)']:.2f}%", RISK_MED_COLOR)

    with m2:
        st.subheader("Fraud Detection Model — LightGBM (Test Set)")
        f1_col, f2_col, f3_col = st.columns(3)
        with f1_col:
            render_kpi_card("PR-AUC", f"{f_meta['PR-AUC']:.4f}", f"ROC-AUC: {f_meta['ROC-AUC']:.4f}", ACCENT_BLUE)
        with f2_col:
            render_kpi_card("Fraud Recall", f"{f_meta['Recall (%)']:.2f}%", f"Precision: {f_meta['Precision (%)']:.2f}%", RISK_LOW_COLOR)
        with f3_col:
            render_kpi_card("F1-Score", f"{f_meta['F1 (%)']:.2f}%", f"FPR: {f_meta['FPR (%)']:.4f}%", RISK_HIGH_COLOR)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Charts Row
    ch1, ch2 = st.columns(2)
    with ch1:
        tier_counts = (
            pd.Series(c_tiers)
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Customers"]
        fig_risk = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Customers",
            color="Risk Tier",
            text="Customers",
            color_discrete_map={
                "Low": RISK_LOW_COLOR,
                "Medium": RISK_MED_COLOR,
                "High": RISK_HIGH_COLOR,
            },
            title="Credit Default Test Split — Customer Risk Tier Distribution (n=6,000)",
        )
        fig_risk.update_traces(texttemplate="%{text:,}", textposition="outside", textfont=dict(color=TEXT_PRIMARY))
        fig_risk.update_yaxes(range=[0, int(tier_counts["Customers"].max() * 1.15)])
        fig_risk.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_risk, height=400), use_container_width=True)

    with ch2:
        y_f = snapshot["fraud_y_test"]
        fraud_dist_df = pd.DataFrame(
            {
                "Category": [
                    "Actual Genuine",
                    "Predicted Genuine",
                    "Actual Fraud",
                    "Flagged Suspicious",
                ],
                "Transactions": [
                    int(np.sum(y_f == 0)),
                    int(np.sum(f_probs < f_thr)),
                    int(np.sum(y_f == 1)),
                    f_flagged,
                ],
                "Group": ["Actual", "Model Prediction", "Actual", "Model Prediction"],
            }
        )
        fig_fraud = px.bar(
            fraud_dist_df,
            x="Category",
            y="Transactions",
            color="Group",
            text="Transactions",
            log_y=True,
            color_discrete_map={"Actual": PRIMARY_BLUE, "Model Prediction": TEAL_ACCENT},
            title="Fraud Test Split — Actual vs. Predicted Transaction Counts (Log Scale)",
        )
        fig_fraud.update_traces(texttemplate="%{text:,}", textposition="outside", textfont=dict(color=TEXT_PRIMARY))
        st.plotly_chart(style_plotly_fig(fig_fraud, height=400), use_container_width=True)

    # Model Comparison Highlights
    st.subheader("Model Comparison Highlights (Untouched Test Sets)")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Credit Default — 5-Model Ranking (Sorted by ROC-AUC)**")
        st.dataframe(
            credit_comp[
                ["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)", "ROC-AUC", "PR-AUC"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    with t2:
        st.markdown("**Fraud Detection — 5-Model Ranking (Sorted by PR-AUC)**")
        st.dataframe(
            fraud_comp[
                ["Model", "Variant", "Precision (%)", "Recall (%)", "F1 (%)", "ROC-AUC", "PR-AUC"]
            ],
            use_container_width=True,
            hide_index=True,
        )
