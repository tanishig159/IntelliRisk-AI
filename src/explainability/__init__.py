"""Explainable AI (SHAP) utilities for IntelliRisk AI Phase 3."""

from src.explainability.shap_explainer import (
    ShapExplainerBundle,
    build_shap_bundle,
    compute_global_shap,
    explain_single_prediction,
)

__all__ = [
    "ShapExplainerBundle",
    "build_shap_bundle",
    "compute_global_shap",
    "explain_single_prediction",
]
