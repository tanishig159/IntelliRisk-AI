"""Page 2: Interactive Credit Default Risk Assessment."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import (
    ACCENT_BLUE,
    RISK_HIGH_COLOR,
    RISK_LOW_COLOR,
    RISK_MED_COLOR,
    TEXT_PRIMARY,
    classify_credit_risk,
    get_untouched_test_splits,
    load_selected_artifact,
    load_shap_bundle_cached,
    render_kpi_card,
    render_page_header,
    render_risk_pill,
    style_plotly_fig,
)
from src.explainability.shap_explainer import explain_single_prediction

PAY_STATUS_OPTIONS = {
    -2: "-2 (No consumption)",
    -1: "-1 (Paid duly)",
    0: "0 (Revolving credit)",
    1: "1 (1 month delay)",
    2: "2 (2 months delay)",
    3: "3 (3 months delay)",
    4: "4 (4 months delay)",
    5: "5 (5 months delay)",
    6: "6 (6 months delay)",
    7: "7 (7 months delay)",
    8: "8 (8 months delay)",
}

SEX_OPTIONS = {1: "Male (1)", 2: "Female (2)"}
EDUCATION_OPTIONS = {
    1: "Graduate School (1)",
    2: "University (2)",
    3: "High School (3)",
    4: "Others (4)",
}
MARRIAGE_OPTIONS = {1: "Married (1)", 2: "Single (2)", 3: "Others (3)"}


def _default_form_values() -> dict[str, int | float]:
    """Neutral baseline values matching valid UCI Credit Default domain ranges."""
    return {
        "LIMIT_BAL": 140000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 2,
        "AGE": 34,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 22000,
        "BILL_AMT2": 21000,
        "BILL_AMT3": 20000,
        "BILL_AMT4": 19000,
        "BILL_AMT5": 18000,
        "BILL_AMT6": 17000,
        "PAY_AMT1": 2100,
        "PAY_AMT2": 2000,
        "PAY_AMT3": 1800,
        "PAY_AMT4": 1500,
        "PAY_AMT5": 1500,
        "PAY_AMT6": 1500,
    }


def _validate_credit_inputs(row: dict[str, float | int]) -> list[str]:
    """Validate user inputs against financial & UCI schema constraints."""
    errors: list[str] = []
    if row["LIMIT_BAL"] <= 0:
        errors.append("Credit limit (`LIMIT_BAL`) must be greater than 0.")
    if not (18 <= row["AGE"] <= 100):
        errors.append("Customer `AGE` must be between 18 and 100.")
    for i in range(1, 7):
        if row[f"PAY_AMT{i}"] < 0:
            errors.append(f"`PAY_AMT{i}` cannot be negative.")
    return errors


def render_credit_risk_page() -> None:
    """Render the interactive Credit Default Risk Assessment page."""
    render_page_header(
        title="Credit Default Risk Assessment",
        subtitle=(
            "Assess individual customer credit default likelihood using the "
            "serialized LightGBM pipeline and inspect local SHAP feature drivers."
        ),
        badge="Pipeline A • UCI Credit Default Model",
    )

    artifact = load_selected_artifact("credit_default")
    metadata = artifact["metadata"]
    threshold = float(metadata["threshold"])
    raw_features = list(metadata["feature_names_raw"])
    shap_bundle = load_shap_bundle_cached("credit_default")

    if "credit_form_values" not in st.session_state:
        st.session_state["credit_form_values"] = _default_form_values()

    # Optional loader from real untouched test split for fast demonstration
    with st.expander("Load an Actual Customer Record from Untouched Test Split (Optional)", expanded=False):
        snapshot = get_untouched_test_splits()
        X_c_test = snapshot["credit_X_test"]
        y_c_test = snapshot["credit_y_test"]
        max_idx = len(X_c_test) - 1
        col_sel, col_btn = st.columns([3, 1])
        with col_sel:
            sample_pos = st.number_input(
                f"Test record index (0 to {max_idx:,})",
                min_value=0,
                max_value=max_idx,
                value=0,
                step=1,
            )
        with col_btn:
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("Load Test Record", use_container_width=True):
                row_vals = X_c_test.iloc[int(sample_pos)].to_dict()
                # Map undocumented codes to valid UI select options
                if row_vals["EDUCATION"] not in EDUCATION_OPTIONS:
                    row_vals["EDUCATION"] = 4
                if row_vals["MARRIAGE"] not in MARRIAGE_OPTIONS:
                    row_vals["MARRIAGE"] = 3
                st.session_state["credit_form_values"] = {
                    k: int(v) for k, v in row_vals.items()
                }
                st.session_state["credit_loaded_actual"] = int(y_c_test[int(sample_pos)])
                st.info(
                    f"Loaded real test record #{int(sample_pos)} "
                    f"(actual label: {'Default (1)' if y_c_test[int(sample_pos)] == 1 else 'Non-Default (0)'})."
                )

    vals = st.session_state["credit_form_values"]

    with st.form("credit_default_assessment_form"):
        st.subheader("1. Customer Profile & Credit Limit")
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            limit_bal = st.number_input(
                "Credit Limit (NT$)", min_value=1000, max_value=2000000, value=int(vals["LIMIT_BAL"]), step=10000
            )
        with p2:
            sex = st.selectbox(
                "Gender", options=list(SEX_OPTIONS.keys()), index=list(SEX_OPTIONS.keys()).index(int(vals["SEX"])), format_func=lambda k: SEX_OPTIONS[k]
            )
        with p3:
            education = st.selectbox(
                "Education", options=list(EDUCATION_OPTIONS.keys()), index=list(EDUCATION_OPTIONS.keys()).index(int(vals["EDUCATION"])), format_func=lambda k: EDUCATION_OPTIONS[k]
            )
        with p4:
            marriage = st.selectbox(
                "Marital Status", options=list(MARRIAGE_OPTIONS.keys()), index=list(MARRIAGE_OPTIONS.keys()).index(int(vals["MARRIAGE"])), format_func=lambda k: MARRIAGE_OPTIONS[k]
            )
        with p5:
            age = st.number_input("Age (Years)", min_value=18, max_value=100, value=int(vals["AGE"]), step=1)

        st.subheader("2. Repayment Status (Past 6 Months)")
        pay_cols = st.columns(6)
        pay_keys = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        pay_labels = ["Sept (PAY_0)", "Aug (PAY_2)", "Jul (PAY_3)", "Jun (PAY_4)", "May (PAY_5)", "Apr (PAY_6)"]
        pay_inputs: dict[str, int] = {}
        pay_opts = list(PAY_STATUS_OPTIONS.keys())
        for col_ui, key, lbl in zip(pay_cols, pay_keys, pay_labels):
            with col_ui:
                cur_val = int(vals[key])
                idx = pay_opts.index(cur_val) if cur_val in pay_opts else 2
                pay_inputs[key] = st.selectbox(
                    lbl, options=pay_opts, index=idx, format_func=lambda k: PAY_STATUS_OPTIONS[k]
                )

        st.subheader("3. Monthly Bill Statement Amounts (NT$)")
        bill_cols = st.columns(6)
        bill_inputs: dict[str, int] = {}
        for i, col_ui in enumerate(bill_cols, start=1):
            with col_ui:
                bill_inputs[f"BILL_AMT{i}"] = st.number_input(
                    f"BILL_AMT{i}", min_value=-500000, max_value=2000000, value=int(vals[f"BILL_AMT{i}"]), step=1000
                )

        st.subheader("4. Previous Monthly Payment Amounts (NT$)")
        pay_amt_cols = st.columns(6)
        pay_amt_inputs: dict[str, int] = {}
        for i, col_ui in enumerate(pay_amt_cols, start=1):
            with col_ui:
                pay_amt_inputs[f"PAY_AMT{i}"] = st.number_input(
                    f"PAY_AMT{i}", min_value=0, max_value=2000000, value=int(vals[f"PAY_AMT{i}"]), step=500
                )

        submitted = st.form_submit_button("Run Credit Default Assessment", type="primary", use_container_width=True)

    if submitted:
        input_row = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            **pay_inputs,
            **bill_inputs,
            **pay_amt_inputs,
        }
        st.session_state["credit_form_values"] = input_row
        errors = _validate_credit_inputs(input_row)
        if errors:
            for err in errors:
                st.error(err)
            return

        input_df = pd.DataFrame([input_row])[raw_features]
        explanation = explain_single_prediction(shap_bundle, input_df, top_n=10)
        prob = explanation["probability"]
        risk_tier = classify_credit_risk(prob, threshold)
        flagged = prob >= threshold

        st.markdown("---")
        st.subheader("Prediction & Risk Summary")

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Default Probability", f"{prob * 100:.2f}%", "LightGBM prediction", ACCENT_BLUE)
        with r2:
            tier_color = {"Low": RISK_LOW_COLOR, "Medium": RISK_MED_COLOR, "High": RISK_HIGH_COLOR}[risk_tier]
            render_kpi_card("Risk Classification", f"{risk_tier} Risk", "Low <20% | Med 20-50% | High >=50%", tier_color)
        with r3:
            render_kpi_card("Decision Threshold", f"{threshold * 100:.2f}%", f"Raw cutoff: {threshold:.4f}", ACCENT_BLUE)
        with r4:
            alert_lbl = "FLAGGED (Default)" if flagged else "PASS (Non-Default)"
            alert_col = RISK_HIGH_COLOR if flagged else RISK_LOW_COLOR
            render_kpi_card("Threshold Decision", alert_lbl, "Compared vs. OOF threshold", alert_col)

        st.markdown(
            f"<div style='margin:0.8rem 0; background:#FFFFFF; border:1px solid #E2E8F0; "
            f"border-radius:10px; padding:0.85rem 1rem;'>{render_risk_pill(risk_tier)} &nbsp; "
            f"<span style='color:{TEXT_PRIMARY}; font-weight:500;'>{explanation['summary_text']}</span></div>",
            unsafe_allow_html=True,
        )

        # SHAP Local Feature Contribution Chart
        top_df = explanation["top_contributions_df"].iloc[::-1]
        colors = [
            RISK_HIGH_COLOR if v >= 0 else RISK_LOW_COLOR
            for v in top_df["SHAP Contribution"]
        ]
        fig_shap = go.Figure(
            go.Bar(
                x=top_df["SHAP Contribution"],
                y=top_df["Feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in top_df["SHAP Contribution"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY),
            )
        )
        fig_shap.update_layout(
            title="Top 10 Most Influential Features (Local SHAP Log-Odds Impact)",
            xaxis_title="SHAP Contribution (+ Increases Default Risk | - Decreases Risk)",
            yaxis_title="Model Feature",
        )
        st.plotly_chart(style_plotly_fig(fig_shap, height=430), use_container_width=True)

        with st.expander("Inspect Full Feature Contribution Table (All 38 Model Features)"):
            st.dataframe(
                explanation["contributions_df"].style.format(
                    {"Transformed Value": "{:.4f}", "SHAP Contribution": "{:+.4f}", "Abs Contribution": "{:.4f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )
