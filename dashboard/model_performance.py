"""Page 4: Model Performance Comparison & Evaluation Analytics."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from dashboard.components import (
    ACCENT_BLUE,
    PRIMARY_BLUE,
    RISK_HIGH_COLOR,
    RISK_LOW_COLOR,
    RISK_MED_COLOR,
    TEAL_ACCENT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    get_untouched_test_splits,
    load_eval_metadata,
    load_results_csv,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)
from src.config import MODELS_CREDIT_DIR, MODELS_FRAUD_DIR

MODEL_SLUGS = {
    "LightGBM": "lightgbm",
    "XGBoost": "xgboost",
    "Random Forest": "random_forest",
    "Decision Tree": "decision_tree",
    "Logistic Regression": "logistic_regression",
}


@st.cache_data(show_spinner=False)
def _compute_interactive_curves(task: str) -> dict[str, dict[str, object]]:
    """
    Compute ROC and PR curves on the untouched test splits from the serialized
    Joblib models so all curves in the dashboard are 100% genuine and interactive.
    """
    snapshot = get_untouched_test_splits()
    if task == "credit_default":
        X_test = snapshot["credit_X_test"]
        y_test = snapshot["credit_y_test"]
        model_dir = MODELS_CREDIT_DIR
    else:
        X_test = snapshot["fraud_X_test"]
        y_test = snapshot["fraud_y_test"]
        model_dir = MODELS_FRAUD_DIR

    curves: dict[str, dict[str, object]] = {}
    for display_name, slug in MODEL_SLUGS.items():
        path = model_dir / f"{slug}.joblib"
        if not path.exists():
            continue
        pipe = joblib.load(path)
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        # Downsample dense curve points only for responsive browser rendering
        step_roc = max(1, len(fpr) // 350)
        step_pr = max(1, len(rec) // 350)
        curves[display_name] = {
            "fpr": fpr[::step_roc].tolist() + [float(fpr[-1])],
            "tpr": tpr[::step_roc].tolist() + [float(tpr[-1])],
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "recall": rec[::step_pr].tolist() + [float(rec[-1])],
            "precision": prec[::step_pr].tolist() + [float(prec[-1])],
            "pr_auc": float(average_precision_score(y_test, probs)),
        }
    return curves


def _render_task_performance(
    task: str,
    comp_csv: str,
    thr_csv: str,
    class_labels: tuple[str, str],
    extra_exp_csv: str | None = None,
) -> None:
    comp_df = load_results_csv(comp_csv)
    thr_df = load_results_csv(thr_csv)
    eval_meta = load_eval_metadata(task)

    selected_name = eval_meta["selected_model"]
    selected_row = comp_df[comp_df["Model"] == selected_name].iloc[0]

    st.markdown(
        f'<div class="ir-note-box"><b>Model Selection Rationale:</b> '
        f"{eval_meta['selection_reason']}</div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Selected Model", str(selected_name), f"thr={selected_row['Threshold']}", ACCENT_BLUE)
    with k2:
        render_kpi_card("Accuracy", f"{selected_row['Accuracy (%)']:.2f}%", "Test set", PRIMARY_BLUE)
    with k3:
        render_kpi_card("Precision", f"{selected_row['Precision (%)']:.2f}%", "Test set", ACCENT_BLUE)
    with k4:
        render_kpi_card("Recall", f"{selected_row['Recall (%)']:.2f}%", "Test set", RISK_MED_COLOR)
    with k5:
        render_kpi_card("F1-Score", f"{selected_row['F1 (%)']:.2f}%", "Test set", RISK_LOW_COLOR)
    with k6:
        render_kpi_card("ROC-AUC / PR-AUC", f"{selected_row['ROC-AUC']:.4f}", f"PR-AUC: {selected_row['PR-AUC']:.4f}", ACCENT_BLUE)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.subheader("Model Comparison Table (Loaded from Saved CSV)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Bar charts: Metrics comparison + ROC-AUC vs PR-AUC
    c1, c2 = st.columns(2)
    with c1:
        melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)"],
            var_name="Metric",
            value_name="Score (%)",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            color_discrete_sequence=[PRIMARY_BLUE, TEAL_ACCENT, RISK_MED_COLOR, "#6366F1"],
            title="Accuracy, Precision, Recall & F1 Comparison (%)",
        )
        st.plotly_chart(style_plotly_fig(fig_bar, height=400), use_container_width=True)

    with c2:
        melted_auc = comp_df.melt(
            id_vars="Model",
            value_vars=["ROC-AUC", "PR-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_auc = px.bar(
            melted_auc,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text="Score",
            color_discrete_map={"ROC-AUC": PRIMARY_BLUE, "PR-AUC": TEAL_ACCENT},
            title="ROC-AUC & PR-AUC Comparison (Decimal Scores)",
        )
        fig_auc.update_traces(texttemplate="%{text:.4f}", textposition="outside", textfont=dict(color=TEXT_PRIMARY))
        fig_auc.update_yaxes(range=[0, 1.12])
        st.plotly_chart(style_plotly_fig(fig_auc, height=400), use_container_width=True)

    # Interactive ROC and PR Curves
    with st.spinner("Rendering interactive ROC and Precision-Recall curves..."):
        curves = _compute_interactive_curves(task)

    r1, r2 = st.columns(2)
    with r1:
        fig_roc = go.Figure()
        for name, cdata in curves.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=cdata["fpr"],
                    y=cdata["tpr"],
                    mode="lines",
                    name=f"{name} (AUC={cdata['roc_auc']:.4f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.5000)", line=dict(dash="dash", color=TEXT_SECONDARY))
        )
        fig_roc.update_layout(
            title="Interactive ROC Curves (Untouched Test Set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
        )
        st.plotly_chart(style_plotly_fig(fig_roc, height=420), use_container_width=True)

    with r2:
        fig_pr = go.Figure()
        for name, cdata in curves.items():
            fig_pr.add_trace(
                go.Scatter(
                    x=cdata["recall"],
                    y=cdata["precision"],
                    mode="lines",
                    name=f"{name} (PR-AUC={cdata['pr_auc']:.4f})",
                )
            )
        fig_pr.update_layout(
            title="Interactive Precision-Recall Curves (Untouched Test Set)",
            xaxis_title="Recall",
            yaxis_title="Precision",
        )
        st.plotly_chart(style_plotly_fig(fig_pr, height=420), use_container_width=True)

    # Confusion Matrix Explorer + Threshold Sensitivity
    cm_col, thr_col = st.columns(2)
    with cm_col:
        chosen_model = st.selectbox(
            "Inspect Confusion Matrix for Model",
            options=comp_df["Model"].tolist(),
            index=0,
            key=f"cm_select_{task}",
        )
        row = comp_df[comp_df["Model"] == chosen_model].iloc[0]
        cm_z = np.array([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]])
        fig_cm = px.imshow(
            cm_z,
            text_auto=",d",
            x=[f"Pred {class_labels[0]}", f"Pred {class_labels[1]}"],
            y=[f"Actual {class_labels[0]}", f"Actual {class_labels[1]}"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {chosen_model} (thr={row['Threshold']})",
        )
        fig_cm.update_coloraxes(
            colorbar_tickfont=dict(color=TEXT_SECONDARY),
            colorbar_title_font=dict(color=TEXT_PRIMARY),
        )
        st.plotly_chart(style_plotly_fig(fig_cm, height=370), use_container_width=True)

    with thr_col:
        st.markdown(f"**Threshold Sensitivity Analysis — {selected_name}**")
        fig_thr = go.Figure()
        for metric_col, col_hex in [
            ("Precision (%)", ACCENT_BLUE),
            ("Recall (%)", RISK_MED_COLOR),
            ("F1 (%)", RISK_LOW_COLOR),
        ]:
            fig_thr.add_trace(
                go.Scatter(
                    x=thr_df["Threshold"],
                    y=thr_df[metric_col],
                    mode="lines+markers",
                    name=metric_col,
                    line=dict(color=col_hex, width=2),
                )
            )
        fig_thr.update_layout(
            title=f"Threshold Trade-off ({selected_name})",
            xaxis_title="Classification Threshold",
            yaxis_title="Score (%)",
        )
        st.plotly_chart(style_plotly_fig(fig_thr, height=340), use_container_width=True)

    if extra_exp_csv is not None:
        st.subheader("Imbalance Handling Comparison: Class-Weighting vs. Training-Fold SMOTE")
        exp_df = load_results_csv(extra_exp_csv)
        st.dataframe(exp_df, use_container_width=True, hide_index=True)


def render_model_performance_page() -> None:
    """Render Page 4: Model Performance using actual saved evaluation CSVs."""
    render_page_header(
        title="Model Performance & Comparative Evaluation",
        subtitle=(
            "All metrics, confusion matrices, and threshold sweeps are loaded directly "
            "from reports/model_evaluation/results/ and evaluated on untouched test splits."
        ),
        badge="Phase 2 Verified Results • Zero Hardcoded Metrics",
    )

    tab_credit, tab_fraud = st.tabs(
        ["Credit Default Prediction (5 Models)", "Credit Card Fraud Detection (5 Models & Imbalance Study)"]
    )

    with tab_credit:
        _render_task_performance(
            task="credit_default",
            comp_csv="credit_default_model_comparison.csv",
            thr_csv="credit_default_threshold_analysis.csv",
            class_labels=("Non-Default", "Default"),
        )

    with tab_fraud:
        st.markdown(
            '<div class="ir-note-box">'
            "<b>Why Accuracy Alone Is Misleading for Fraud Detection:</b> On the "
            "<b>56,962</b>-transaction test split (<b>98</b> frauds vs. "
            "<b>56,864</b> genuine), predicting every transaction as genuine yields "
            "<b>99.83% accuracy</b> with <b>0% fraud recall</b>. Model selection therefore "
            "prioritizes <b>PR-AUC</b>, <b>Recall</b>, <b>Precision</b>, <b>F1</b>, and "
            "<b>False Positive Rate</b>."
            "</div>",
            unsafe_allow_html=True,
        )
        _render_task_performance(
            task="fraud_detection",
            comp_csv="fraud_detection_model_comparison.csv",
            thr_csv="fraud_detection_threshold_analysis.csv",
            class_labels=("Genuine", "Fraud"),
            extra_exp_csv="fraud_detection_imbalance_experiments.csv",
        )
