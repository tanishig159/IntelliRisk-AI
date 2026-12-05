"""
Model comparison, selection rationale, and CSV/JSON reporting for IntelliRisk AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.metrics import ModelEvaluationResult


def build_comparison_dataframe(
    results: list[ModelEvaluationResult],
    sort_by: str = "ROC-AUC",
) -> pd.DataFrame:
    """
    Build a sorted comparison DataFrame from ModelEvaluationResult objects.
    """
    if not results:
        raise ValueError("Cannot build comparison table from empty results list.")

    df = pd.DataFrame([res.to_row_dict() for res in results])
    if sort_by in df.columns:
        df = df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)
    return df


def select_best_credit_default_model(
    results: list[ModelEvaluationResult],
) -> tuple[ModelEvaluationResult, str]:
    """
    Select the best Credit Default model without relying on accuracy alone.

    Selection criteria:
    - Primary ranking by ROC-AUC (overall ranking discrimination across risk thresholds).
    - Secondary tie-breaking by PR-AUC and F1-score to ensure strong identification
      of defaulting customers without excessive false alarms.
    """
    if not results:
        raise ValueError("No Credit Default model results provided.")

    ranked = sorted(
        results,
        key=lambda r: (round(r.roc_auc, 6), round(r.pr_auc, 6), round(r.f1_pct, 4)),
        reverse=True,
    )
    best = ranked[0]
    reason = (
        f"Selected '{best.model_name}' because it achieved the highest ROC-AUC "
        f"({best.roc_auc:.4f}) and strong PR-AUC ({best.pr_auc:.4f}) with "
        f"F1={best.f1_pct:.2f}% (Recall={best.recall_pct:.2f}%, "
        f"Precision={best.precision_pct:.2f}%, Accuracy={best.accuracy_pct:.2f}%) "
        f"at threshold={best.threshold:.3f} on the untouched test set."
    )
    return best, reason


def select_best_fraud_model(
    results: list[ModelEvaluationResult],
) -> tuple[ModelEvaluationResult, str]:
    """
    Select the best Fraud Detection model using imbalance-aware metrics.

    Accuracy is intentionally NOT used as the selection criterion because on the
    577.9:1 imbalanced fraud test set, predicting all transactions as genuine yields
    ~99.83% accuracy while achieving 0% fraud recall.

    Selection criteria:
    - Primary: PR-AUC (Average Precision), which directly summarizes precision-recall
      trade-offs on the rare positive class.
    - Secondary: F1-score and Recall (catching fraud) alongside low False Positive Rate.
    """
    if not results:
        raise ValueError("No Fraud Detection model results provided.")

    ranked = sorted(
        results,
        key=lambda r: (
            round(r.pr_auc, 6),
            round(r.f1_pct, 4),
            round(r.recall_pct, 4),
            -round(r.fpr_pct, 6),
        ),
        reverse=True,
    )
    best = ranked[0]
    reason = (
        f"Selected '{best.model_name}' ({best.experiment_variant}) because it "
        f"achieved the highest PR-AUC ({best.pr_auc:.4f}) with ROC-AUC={best.roc_auc:.4f}, "
        f"Recall={best.recall_pct:.2f}% ({best.tp} of {best.tp + best.fn} frauds caught), "
        f"Precision={best.precision_pct:.2f}%, F1={best.f1_pct:.2f}%, and "
        f"FPR={best.fpr_pct:.4f}% ({best.fp} false positives out of {best.tn + best.fp:,} "
        f"genuine transactions) at threshold={best.threshold:.3f}."
    )
    return best, reason


def save_comparison_reports(
    results: list[ModelEvaluationResult],
    best_result: ModelEvaluationResult,
    selection_reason: str,
    output_dir: str | Path,
    file_prefix: str,
    sort_by: str,
    extra_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    """
    Persist model comparison CSV, markdown-friendly summary CSV, and JSON metadata.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = build_comparison_dataframe(results, sort_by=sort_by)
    comparison_csv = out_dir / f"{file_prefix}_model_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    # Save exact 7-column markdown comparison table CSV as specified
    summary_cols = [
        "Model",
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1 (%)",
        "ROC-AUC",
        "PR-AUC",
    ]
    summary_df = comparison_df[summary_cols].rename(
        columns={
            "Accuracy (%)": "Accuracy",
            "Precision (%)": "Precision",
            "Recall (%)": "Recall",
            "F1 (%)": "F1",
        }
    )
    summary_csv = out_dir / f"{file_prefix}_summary_table.csv"
    summary_df.to_csv(summary_csv, index=False)

    metadata_json = out_dir / f"{file_prefix}_evaluation_metadata.json"
    payload: dict[str, Any] = {
        "task": file_prefix,
        "selected_model": best_result.model_name,
        "selected_variant": best_result.experiment_variant,
        "selection_reason": selection_reason,
        "selected_threshold": best_result.threshold,
        "models": [r.to_metadata_dict() for r in results],
    }
    metadata_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_paths: dict[str, Path] = {
        "comparison_csv": comparison_csv,
        "summary_csv": summary_csv,
        "metadata_json": metadata_json,
    }

    if extra_tables:
        for name, table_df in extra_tables.items():
            table_path = out_dir / f"{file_prefix}_{name}.csv"
            table_df.to_csv(table_path, index=False)
            saved_paths[name] = table_path

    return saved_paths
