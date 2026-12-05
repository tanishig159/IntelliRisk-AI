"""
IntelliRisk AI — Intelligent Credit Risk & Fraud Detection Platform.

Main Streamlit application entry point (Phase 3).
Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard.components import inject_fintech_theme
from dashboard.credit_risk import render_credit_risk_page
from dashboard.explainability import render_explainability_page
from dashboard.fraud_detection import render_fraud_detection_page
from dashboard.model_performance import render_model_performance_page
from dashboard.overview import render_overview_page

PAGES = {
    "Executive Overview": render_overview_page,
    "Credit Default Risk": render_credit_risk_page,
    "Fraud Detection": render_fraud_detection_page,
    "Model Performance": render_model_performance_page,
    "Explainable AI (SHAP)": render_explainability_page,
}


def main() -> None:
    """Configure Streamlit app layout, sidebar navigation, and page routing."""
    st.set_page_config(
        page_title="IntelliRisk AI | Credit Risk & Fraud Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_fintech_theme()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size: 1.4rem; font-weight: 800; color: #172554; letter-spacing: 0.01em;">
                    IntelliRisk <span style="color: #2563EB;">AI</span>
                </div>
                <div style="font-size: 0.82rem; color: #475569; margin-top: 0.2rem; font-weight: 500;">
                    Credit Risk & Fraud Detection Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            index=0,
        )
        st.markdown("---")
        st.markdown(
            """
            <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.75rem 0.9rem; font-size: 0.80rem; color: #475569; line-height: 1.55;">
                <b style="color: #172554;">Runtime Mode:</b> 100% Local Python<br/>
                <b style="color: #172554;">Models:</b> LightGBM (Joblib)<br/>
                <b style="color: #172554;">Explainability:</b> SHAP TreeExplainer<br/>
                <b style="color: #172554;">External APIs:</b> None
            </div>
            """,
            unsafe_allow_html=True,
        )

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
