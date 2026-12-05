"""Page 5: Explainable AI (SHAP) for Credit Default & Fraud Detection."""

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
    TEAL_ACCENT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    get_untouched_test_splits,
    load_shap_bundle_cached,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)
from src.explainability.shap_explainer import (
    compute_global_shap,
    explain_single_prediction,
)


@st.cache_data(show_spinner=False)
def _compute_cached_shap_summary(task: str, n_samples: int = 300) -> dict[str, object]:
    """
    Compute global SHAP values over a representative stratified sample from
    the untouched test split using the cached TreeExplainer.
    """
    snapshot = get_untouched_test_splits()
    bundle = load_shap_bundle_cached(task)

    if task == "credit_default":
        X_test = snapshot["credit_X_test"]
        y_test = snapshot["credit_y_test"]
        sample_df = X_test.iloc[:n_samples].copy()
        sample_y = y_test[:n_samples]
    else:
        X_test = snapshot["fraud_X_test"]
        y_test = snapshot["fraud_y_test"]
        # Include all 98 untouched test frauds + 202 genuine test transactions
        fraud_part = X_test[y_test == 1]
        n_gen = max(1, n_samples - len(fraud_part))
        gen_part = X_test[y_test == 0].sample(n=n_gen, random_state=42)
        sample_df = pd.concat([fraud_part, gen_part], axis=0)
        sample_y = np.concatenate(
            [np.ones(len(fraud_part), dtype=int), np.zeros(len(gen_part), dtype=int)]
        )

    res = compute_global_shap(bundle, sample_df)
    res["sample_raw"] = sample_df
    res["sample_y"] = sample_y
    res["model_name"] = bundle.model_name
    res["threshold"] = bundle.threshold
    return res


def _build_plotly_beeswarm(
    importance_df: pd.DataFrame,
    shap_values: np.ndarray,
    X_transformed: pd.DataFrame,
    top_k: int = 12,
    title: str = "SHAP Summary Plot",
) -> go.Figure:
    """Create an interactive Plotly beeswarm-style SHAP summary plot."""
    top_features = importance_df.head(top_k)["Feature"].tolist()[::-1]
    col_indices = {col: idx for idx, col in enumerate(X_transformed.columns)}
    rng = np.random.default_rng(42)

    fig = go.Figure()
    for y_pos, feat in enumerate(top_features):
        c_idx = col_indices[feat]
        sv = shap_values[:, c_idx]
        vals = X_transformed[feat].to_numpy(dtype=float)

        # Min-max normalize feature values per feature for Blue->Red color scale
        vmin, vmax = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
        if vmax > vmin:
            norm_vals = np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0)
        else:
            norm_vals = np.full_like(vals, 0.5)

        jitter = rng.uniform(-0.24, 0.24, size=len(sv))
        fig.add_trace(
            go.Scatter(
                x=sv,
                y=y_pos + jitter,
                mode="markers",
                name=feat,
                showlegend=False,
                marker=dict(
                    size=5.5,
                    opacity=0.72,
                    color=norm_vals,
                    colorscale="RdBu_r",
                    cmin=0.0,
                    cmax=1.0,
                    showscale=(y_pos == len(top_features) - 1),
                    colorbar=dict(
                        title=dict(text="Feature Value", font=dict(color=TEXT_PRIMARY)),
                        tickvals=[0.0, 1.0],
                        ticktext=["Low", "High"],
                        tickfont=dict(color=TEXT_SECONDARY),
                        len=0.75,
                    ),
                ),
                customdata=vals,
                hovertemplate=(
                    f"<b>{feat}</b><br>"
                    "SHAP value: %{x:+.4f}<br>"
                    "Feature value: %{customdata:.3f}<extra></extra>"
                ),
            )
        )

    fig.add_vline(x=0.0, line_color=TEXT_SECONDARY, line_width=1.2, line_dash="dot")
    fig.update_yaxes(
        tickvals=list(range(len(top_features))),
        ticktext=top_features,
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Value (Impact on Log-Odds of Positive Class)",
        yaxis_title="",
    )
    return style_plotly_fig(fig, height=480)


def _render_shap_section(task: str, label: str, note: str) -> None:
    st.markdown(f'<div class="ir-note-box">{note}</div>', unsafe_allow_html=True)

    with st.spinner(f"Computing TreeExplainer SHAP values for {label}..."):
        shap_res = _compute_cached_shap_summary(task, n_samples=300)
        bundle = load_shap_bundle_cached(task)

    imp_df: pd.DataFrame = shap_res["importance_df"]
    sv_matrix: np.ndarray = shap_res["shap_values"]
    X_trans: pd.DataFrame = shap_res["X_transformed"]
    sample_raw: pd.DataFrame = shap_res["sample_raw"]
    sample_y: np.ndarray = shap_res["sample_y"]

    top_feat = imp_df.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Explained Model", str(shap_res["model_name"]), "shap.TreeExplainer", ACCENT_BLUE)
    with k2:
        render_kpi_card("Sample Evaluated", f"{len(sample_raw):,} rows", "Untouched test split", ACCENT_BLUE)
    with k3:
        render_kpi_card("Top Driver", str(top_feat["Feature"]), f"Mean |SHAP|: {top_feat['Mean |SHAP|']:.4f}", RISK_HIGH_COLOR)
    with k4:
        render_kpi_card("Base Log-Odds", f"{shap_res['base_value']:.4f}", f"Cutoff thr={shap_res['threshold']:.4f}", RISK_LOW_COLOR)

    g1, g2 = st.columns(2)
    with g1:
        top12 = imp_df.head(12).iloc[::-1]
        fig_imp = px.bar(
            top12,
            x="Mean |SHAP|",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Positive Avg Impact": RISK_HIGH_COLOR,
                "Negative Avg Impact": TEAL_ACCENT,
            },
            title=f"{label} — Global Feature Importance (Top 12 Mean |SHAP|)",
        )
        st.plotly_chart(style_plotly_fig(fig_imp, height=480), use_container_width=True)

    with g2:
        fig_bee = _build_plotly_beeswarm(
            imp_df,
            sv_matrix,
            X_trans,
            top_k=12,
            title=f"{label} — SHAP Summary Plot (Direction & Magnitude)",
        )
        st.plotly_chart(fig_bee, use_container_width=True)

    # Local Prediction Explanation
    st.subheader(f"Local Prediction Explanation — {label}")
    probs = shap_res["probabilities"]
    default_idx = int(np.argmax(probs))  # highlight highest-probability case by default
    chosen_pos = st.slider(
        f"Select {label} test sample index (defaults to highest predicted risk sample #{default_idx})",
        min_value=0,
        max_value=len(sample_raw) - 1,
        value=default_idx,
        key=f"shap_local_slider_{task}",
    )

    row_raw = sample_raw.iloc[[chosen_pos]]
    local_exp = explain_single_prediction(bundle, row_raw, top_n=10)
    actual_cls = int(sample_y[chosen_pos])

    st.markdown(
        f"**Actual Label:** `{actual_cls}` | "
        f"**Predicted Probability:** `{local_exp['probability']:.2%}` | "
        f"**Threshold:** `{local_exp['threshold']:.2%}` | "
        f"**Base Log-Odds:** `{local_exp['base_value']:.3f}` + "
        f"**Sum(SHAP):** `{local_exp['shap_sum']:+.3f}`"
    )
    st.info(local_exp["summary_text"])

    l1, l2 = st.columns([3, 2])
    with l1:
        top_local = local_exp["top_contributions_df"].iloc[::-1]
        fig_loc = go.Figure(
            go.Bar(
                x=top_local["SHAP Contribution"],
                y=top_local["Feature"],
                orientation="h",
                marker_color=[
                    RISK_HIGH_COLOR if v >= 0 else RISK_LOW_COLOR
                    for v in top_local["SHAP Contribution"]
                ],
                text=[f"{v:+.3f}" for v in top_local["SHAP Contribution"]],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY),
            )
        )
        fig_loc.update_layout(
            title=f"Local Feature Contributions (Sample #{chosen_pos})",
            xaxis_title="SHAP Contribution (+ Increases Risk | - Decreases Risk)",
            yaxis_title="Feature",
        )
        st.plotly_chart(style_plotly_fig(fig_loc, height=400), use_container_width=True)

    with l2:
        st.markdown("**Feature Contribution Breakdown (Top 10)**")
        st.dataframe(
            local_exp["top_contributions_df"][
                ["Feature", "Transformed Value", "SHAP Contribution", "Impact"]
            ].style.format({"Transformed Value": "{:.3f}", "SHAP Contribution": "{:+.4f}"}),
            use_container_width=True,
            hide_index=True,
        )


def render_explainability_page() -> None:
    """Render Page 5: Explainable AI (SHAP)."""
    render_page_header(
        title="Explainable AI (SHAP) — Global & Local Interpretability",
        subtitle=(
            "Inspect how the serialized LightGBM models weigh engineered and "
            "raw features globally and on individual risk predictions using shap.TreeExplainer."
        ),
        badge="Explainable AI • Local TreeExplainer",
    )

    tab_c, tab_f = st.tabs(
        ["Credit Default SHAP Analysis", "Fraud Detection SHAP Analysis"]
    )

    with tab_c:
        _render_shap_section(
            task="credit_default",
            label="Credit Default",
            note=(
                "<b>How to read Credit Default SHAP:</b> Positive SHAP values push the "
                "predicted default probability higher (red), while negative values reduce "
                "default risk (green/blue). Computed on 300 untouched test customers."
            ),
        )

    with tab_f:
        _render_shap_section(
            task="fraud_detection",
            label="Fraud Detection",
            note=(
                "<b>How to read Fraud Detection SHAP:</b> Computed on a 300-transaction "
                "stratified test sample (all 98 actual test frauds + 202 genuine transactions). "
                'Note that <span class="ir-inline-code">V1</span>–'
                '<span class="ir-inline-code">V28</span> are anonymized PCA components '
                "and are interpreted strictly as statistical model signals rather than named attributes."
            ),
        )
