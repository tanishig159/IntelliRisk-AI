"""
Evaluation metrics and threshold-tuning utilities for IntelliRisk AI.

Mandatory metrics computed on untouched test-set predictions:
- Accuracy (%)
- Precision (%)
- Recall (%)
- F1-score (%)
- ROC-AUC (decimal)
- PR-AUC / Average Precision (decimal)
- Confusion matrix counts (TN, FP, FN, TP) and False Positive Rate (%)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ModelEvaluationResult:
    """Structured test-set evaluation result for a single trained classifier."""

    model_name: str
    task_name: str
    threshold: float
    accuracy_pct: float
    precision_pct: float
    recall_pct: float
    f1_pct: float
    roc_auc: float
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    fpr_pct: float
    y_prob: np.ndarray
    fpr_curve: np.ndarray
    tpr_curve: np.ndarray
    precision_curve: np.ndarray
    recall_curve: np.ndarray
    experiment_variant: str = "default"
    cv_score: float | None = None
    best_params: dict[str, Any] | None = None
    fit_time_seconds: float | None = None

    def to_row_dict(self) -> dict[str, Any]:
        """Convert scalar metrics to a flat dictionary for CSV/DataFrame export."""
        return {
            "Model": self.model_name,
            "Variant": self.experiment_variant,
            "Threshold": round(float(self.threshold), 4),
            "Accuracy (%)": round(float(self.accuracy_pct), 2),
            "Precision (%)": round(float(self.precision_pct), 2),
            "Recall (%)": round(float(self.recall_pct), 2),
            "F1 (%)": round(float(self.f1_pct), 2),
            "ROC-AUC": round(float(self.roc_auc), 4),
            "PR-AUC": round(float(self.pr_auc), 4),
            "TN": int(self.tn),
            "FP": int(self.fp),
            "FN": int(self.fn),
            "TP": int(self.tp),
            "FPR (%)": round(float(self.fpr_pct), 4),
            "CV Score": round(float(self.cv_score), 4)
            if self.cv_score is not None
            else None,
            "Fit Time (s)": round(float(self.fit_time_seconds), 2)
            if self.fit_time_seconds is not None
            else None,
        }

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and hyperparameters without large arrays."""
        data = asdict(self)
        for array_key in (
            "y_prob",
            "fpr_curve",
            "tpr_curve",
            "precision_curve",
            "recall_curve",
        ):
            data.pop(array_key, None)
        return data


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    task_name: str,
    threshold: float = 0.5,
    experiment_variant: str = "default",
    cv_score: float | None = None,
    best_params: dict[str, Any] | None = None,
    fit_time_seconds: float | None = None,
) -> ModelEvaluationResult:
    """
    Compute mandatory classification metrics from actual predicted probabilities.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth binary labels (0 or 1) from the untouched test set.
    y_prob : array-like of shape (n_samples,)
        Predicted positive-class probabilities in [0, 1].
    threshold : float, default=0.5
        Decision threshold applied to `y_prob` to produce binary predictions.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.shape[0] != y_prob_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true={y_true_arr.shape[0]} vs y_prob={y_prob_arr.shape[0]}"
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be in [0, 1], got {threshold}.")

    y_pred = (y_prob_arr >= threshold).astype(int)

    acc_pct = accuracy_score(y_true_arr, y_pred) * 100.0
    prec_pct = precision_score(y_true_arr, y_pred, zero_division=0) * 100.0
    rec_pct = recall_score(y_true_arr, y_pred, zero_division=0) * 100.0
    f1_pct = f1_score(y_true_arr, y_pred, zero_division=0) * 100.0

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr_pct = (float(fp) / float(fp + tn) * 100.0) if (fp + tn) > 0 else 0.0

    fpr_curve, tpr_curve, _ = roc_curve(y_true_arr, y_prob_arr)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true_arr, y_prob_arr)

    return ModelEvaluationResult(
        model_name=model_name,
        task_name=task_name,
        threshold=float(threshold),
        accuracy_pct=float(acc_pct),
        precision_pct=float(prec_pct),
        recall_pct=float(rec_pct),
        f1_pct=float(f1_pct),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        fpr_pct=float(fpr_pct),
        y_prob=y_prob_arr,
        fpr_curve=fpr_curve,
        tpr_curve=tpr_curve,
        precision_curve=precision_curve,
        recall_curve=recall_curve,
        experiment_variant=experiment_variant,
        cv_score=cv_score,
        best_params=best_params,
        fit_time_seconds=fit_time_seconds,
    )


def evaluate_at_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | tuple[float, ...],
) -> list[dict[str, float | int]]:
    """
    Evaluate Precision, Recall, F1, Accuracy, and FPR across multiple thresholds.
    """
    rows: list[dict[str, float | int]] = []
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    for thr in thresholds:
        y_pred = (y_prob_arr >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        fpr_pct = (float(fp) / float(fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        rows.append(
            {
                "Threshold": round(float(thr), 3),
                "Accuracy (%)": round(accuracy_score(y_true_arr, y_pred) * 100.0, 2),
                "Precision (%)": round(
                    precision_score(y_true_arr, y_pred, zero_division=0) * 100.0, 2
                ),
                "Recall (%)": round(
                    recall_score(y_true_arr, y_pred, zero_division=0) * 100.0, 2
                ),
                "F1 (%)": round(
                    f1_score(y_true_arr, y_pred, zero_division=0) * 100.0, 2
                ),
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
                "FPR (%)": round(fpr_pct, 4),
            }
        )
    return rows


def select_threshold_from_oof(
    y_true_oof: np.ndarray,
    y_prob_oof: np.ndarray,
    metric: str = "f1",
    min_precision: float = 0.0,
) -> float:
    """
    Select a classification threshold strictly from training out-of-fold
    probabilities (never from test data) to avoid test-set leakage.
    """
    y_true_arr = np.asarray(y_true_oof, dtype=int)
    y_prob_arr = np.asarray(y_prob_oof, dtype=float)
    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)

    if len(thresholds) == 0:
        return 0.5

    # Align precision/recall arrays (length = len(thresholds) + 1) to thresholds
    p = precisions[:-1]
    r = recalls[:-1]

    if metric == "f1":
        denom = np.where((p + r) > 0, p + r, 1.0)
        scores = np.where((p + r) > 0, 2.0 * p * r / denom, 0.0)
    elif metric == "f2":
        denom = np.where((4.0 * p + r) > 0, 4.0 * p + r, 1.0)
        scores = np.where((4.0 * p + r) > 0, 5.0 * p * r / denom, 0.0)
    else:
        raise ValueError(f"Unsupported threshold selection metric: '{metric}'.")

    if min_precision > 0.0:
        valid_mask = p >= min_precision
        if np.any(valid_mask):
            scores = np.where(valid_mask, scores, -1.0)

    best_idx = int(np.argmax(scores))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))
