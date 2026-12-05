"""Evaluation metrics, model comparison, and visualization utilities (Phase 2)."""

from src.evaluation.metrics import (
    ModelEvaluationResult,
    compute_classification_metrics,
    evaluate_at_thresholds,
    select_threshold_from_oof,
)
from src.evaluation.model_comparison import (
    build_comparison_dataframe,
    save_comparison_reports,
    select_best_credit_default_model,
    select_best_fraud_model,
)

__all__ = [
    "ModelEvaluationResult",
    "build_comparison_dataframe",
    "compute_classification_metrics",
    "evaluate_at_thresholds",
    "save_comparison_reports",
    "select_best_credit_default_model",
    "select_best_fraud_model",
    "select_threshold_from_oof",
]
